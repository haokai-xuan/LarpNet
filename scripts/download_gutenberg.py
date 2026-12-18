
import requests
import time
from pathlib import Path

from books import BOOKS

MIRROR = "https://mirror.fi.ossplanet.net/gutenberg"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "gutenberg"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def download_book(book_id, title):
    bid = str(book_id)
    prefix = "/".join(bid[:-1]) or "0"
    directory = f"{MIRROR}/{prefix}/{bid}"

    path = OUTPUT_DIR / f"{bid}_{title}.txt"

    if path.exists():
        print(f"Skipping {title}: already downloaded")
        return

    for suffix in ["-0.txt", ".txt"]:
        url = f"{directory}/{bid}{suffix}"

        try:
            response = requests.get(url, timeout=60)

            if response.status_code == 200:
                text = response.content.decode("utf-8-sig")
                path.write_text(text, encoding="utf-8")
                print(f"Downloaded {title}")
                return

        except (requests.RequestException, UnicodeError):
            pass

        time.sleep(2)

    print(f"Failed to download {title}")

for category, authors in BOOKS.items():
    for author, books in authors.items():
        for book_id, title in books.items():
            download_book(book_id, title)
            time.sleep(2)
