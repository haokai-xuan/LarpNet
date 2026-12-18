import argparse
import json
import os
import sys
import sysconfig
from contextlib import ExitStack
from itertools import batched, islice
from pathlib import Path

from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
SPLITS = ("train", "validation")
PROMPT = """Rewrite the following text in natural, everyday modern English.
Simplify sophisticated vocabulary, archaic expressions, unfamiliar idioms, and complex grammar.
Preserve all meaning, factual details, tense, perspective, emotional tone, ambiguity, irony, and intentional repetition. Do not infer missing context.
Prioritize semantic accuracy over simplicity. Leave already-natural language unchanged where appropriate. Do not summarize, embellish, add information, or omit details.
Example:
Original: It was not I murdered her.
Rewrite: I wasn't the one who murdered her.
Return only the rewritten text.
{target}"""


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def configure_python_headers():
    # Triton compiles its CUDA driver at runtime. Prefer system headers.
    if (Path(sysconfig.get_path("include")) / "Python.h").is_file():
        return
    include = Path(sys.prefix) / "include"
    headers = include / f"python{sysconfig.get_python_version()}"
    if (headers / "Python.h").is_file():
        paths = [str(headers), str(include)]
        if os.environ.get("CPATH"):
            paths.append(os.environ["CPATH"])
        os.environ["CPATH"] = os.pathsep.join(paths)


def parse_args(description, dataset):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--limit", type=int, help="Maximum number of new pairs to generate")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "final" / dataset)
    parser.add_argument("--split", choices=SPLITS, help="Generate pairs for only this split")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")
    return parser, args


def load_generator(parser, args):
    configure_python_headers()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ModuleNotFoundError as error:
        parser.exit(1, f"Missing {error.name}. Run python -m pip install -r requirements.txt\n")

    if not torch.cuda.is_available():
        parser.exit(1, "CUDA unavailable. Check the NVIDIA driver and CUDA support in PyTorch.\n")

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map={"": torch.cuda.current_device()},
        dtype=dtype,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
        ),
    ).eval()

    def generate(messages, *, sample=False):
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": message}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for message in messages
        ]
        inputs = tokenizer(
            prompts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to(model.device)
        with torch.inference_mode():
            sequences = model.generate(
                **inputs, max_new_tokens=256, do_sample=sample,
                repetition_penalty=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = sequences[:, inputs["input_ids"].shape[1]:]
        return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

    return generate


def generate_pairs(description, dataset, load_rows, prompt, source, destination):
    parser, args = parse_args(description, dataset)
    splits = (args.split,) if args.split else SPLITS
    paths = {split: args.output_dir / f"{split}.jsonl" for split in splits}
    completed = {
        row["id"] for path in paths.values() if path.exists() for row in read_rows(path)
    }
    pending = (
        row for row in load_rows(splits)
        if row["split"] in splits and row["id"] not in completed
    )
    rows = list(islice(pending, args.limit)) if args.limit is not None else list(pending)
    if not rows:
        print("All selected targets already have pairs.")
        return

    generate = load_generator(parser, args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, tqdm(total=len(rows), unit="pair", desc=dataset.capitalize()) as progress:
        outputs = {
            split: stack.enter_context(path.open("a", encoding="utf-8"))
            for split, path in paths.items()
        }
        for batch in batched(rows, args.batch_size):
            rewrites = generate([
                prompt.replace("{" + source + "}", row[source]) for row in batch
            ])
            for row, rewrite in zip(batch, rewrites, strict=True):
                rewrite = rewrite.strip()
                if not rewrite:
                    tqdm.write(f"Skipped empty rewrite for {row['id']}")
                else:
                    output = outputs[row["split"]]
                    output.write(json.dumps({**row, destination: rewrite}, ensure_ascii=False) + "\n")
                    output.flush()
                progress.update()


def main():
    generate_pairs(
        "Generate everyday English for Gutenberg targets.",
        "gutenberg",
        lambda splits: read_rows(DATA_DIR / "processed" / "gutenberg_targets.jsonl"),
        PROMPT, source="target", destination="input",
    )


if __name__ == "__main__":
    main()
