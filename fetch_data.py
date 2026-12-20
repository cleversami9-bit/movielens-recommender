"""Download the MovieLens "latest small" dataset from GroupLens.

100,836 ratings, 9,742 movies, 610 users. No account or key needed.
"""
from __future__ import annotations

import argparse
import io
import ssl
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    context = None
    try:  # some Linux images ship an incomplete CA bundle; certifi has the chain
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        context = ssl.create_default_context()
    with urllib.request.urlopen(URL, timeout=180, context=context) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in ("ratings.csv", "movies.csv"):
            target = out / name
            with archive.open(f"ml-latest-small/{name}") as src:
                target.write_bytes(src.read())
            print(f"wrote {target} ({target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
