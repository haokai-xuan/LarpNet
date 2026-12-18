"""Measure training pairs and save length distributions under length_analysis/."""

import json

import numpy as np
import sentencepiece as spm
from matplotlib.figure import Figure

from train_tokenizer import MODEL_PREFIX, ROOT, SPLITS_DIR

OUTPUT_DIR = ROOT / "runs" / "length_analysis"
LIMITS = (32, 48, 64, 96, 128)
SPECIAL_TOKENS = 2  # Reserve BOS and EOS on each side.


def measure(path, tokenizer):
    lengths = []
    with path.open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            pair = []
            for field in ("input", "target"):
                text = row[field]
                pair.extend((len(text.split()), len(tokenizer.encode(text))))
            lengths.append(pair)
    return np.array(lengths)


def report(name, lengths):
    print(f"\n{name} ({len(lengths):,} pairs)")
    print(f"{'Metric':<20}     min      max     mean      std      p50      p90      p95      p99")
    fig = Figure(figsize=(10, 6), layout="constrained")
    fig.suptitle(f"{name}  ·  {len(lengths):,} training pairs")
    axes = fig.subplots(2, 2)
    for i, side in enumerate(("Source", "Target")):
        words, tokens = lengths[:, 2*i:2*i+2].T
        nonempty = words > 0
        ratio = tokens[nonempty] / words[nonempty]
        for label, values in (("words", words), ("tokens", tokens), ("tokens/word", ratio)):
            stats = (values.min(), values.max(), values.mean(), values.std(),
                     *np.percentile(values, [50, 90, 95, 99]))
            print(f"{side + ' ' + label:<20}" + "".join(f"{x:9.2f}" for x in stats))

        for ax, label, values in zip(axes[i], ("words", "tokens"), (words, tokens)):
            # Pool long outliers in the last bin to keep the main distribution visible.
            end = int(np.ceil(np.percentile(values, 99.9)))
            ax.hist(values.clip(max=end), bins=np.arange(end + 2) - 0.5,
                    color=("#217a82", "#6756a3")[i])
            ax.set(xlabel=f"{side} {label} (last bin includes {end}+)", ylabel="Pairs")
    fig.savefig(OUTPUT_DIR / f"{name}.png", dpi=150)

    source, target = lengths[:, [1, 3]].T + SPECIAL_TOKENS
    print("Complete pairs retained (%) including BOS and EOS")
    print("src \\ tgt" + "".join(f"{t:9}" for t in LIMITS))
    coverage = {}
    for s in LIMITS:
        print(f"{s:9}", end="")
        for t in LIMITS:
            coverage[s, t] = np.mean((source <= s) & (target <= t))
            print(f"{100 * coverage[s, t]:9.3f}", end="")
        print()
    return coverage


def main():
    tokenizer = spm.SentencePieceProcessor(model_file=str(MODEL_PREFIX.with_suffix(".model")))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = []
    print("Whitespace words, raw tokens, per-text ratios, population standard deviation")
    for path in sorted(SPLITS_DIR.glob("*/train.jsonl")):
        lengths = measure(path, tokenizer)
        report(path.parent.name, lengths)
        datasets.append(lengths)

    combined = np.concatenate(datasets)
    coverage = report("global", combined)
    # Minimize total sequence budget at 99% coverage, or use best available coverage.
    goal = min(0.99, max(coverage.values()))
    s, t = min((pair for pair in coverage if coverage[pair] >= goal),
               key=lambda pair: (sum(pair), -coverage[pair]))
    words, tokens = combined[:, :2].T
    ratio = tokens[words > 0] / words[words > 0]
    cap = int((s - SPECIAL_TOKENS) / np.percentile(ratio, 95))
    fits = tokens[words <= cap] + SPECIAL_TOKENS <= s
    print(f"\nRecommended source {s}, target {t} ({coverage[s, t]:.3%} retained)")
    print(f"Approximate cap using p95 source tokens/word: {cap} words "
          f"({fits.mean():.3%} of inputs within cap fit the source limit)")


if __name__ == "__main__":
    main()
