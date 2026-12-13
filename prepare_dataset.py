"""Builds the dataset from 10 open-source Python projects.

This is the script that made the train/ and test/ folders. I kept it to show how the
dataset was made, but it doesn't need to be run again. To run it, clone each project
in REPOS into a repos folder at the commit listed in SOURCES.md, then run:

    python prepare_dataset.py repos

It takes every .py file from each project's own library folder, and leaves out the
tests, docs and examples, since those are mostly fixtures and copied snippets. A file
is kept if it is valid UTF-8, parses as Python, has at least 5 tokens, and isn't an
exact copy of a file that was already kept. Each project's files are then shuffled
with a fixed seed and split 70/30 into train/ and test/. Splitting by file means
none of the test code is seen in training, and doing it per project means both sets
have code from every project.
"""

import ast
import random
import shutil
import sys
from pathlib import Path

from dataset import SEED, tokenize_code

REPOS = [
    ("requests", "https://github.com/psf/requests", "Apache-2.0", ["src/requests"]),
    ("flask", "https://github.com/pallets/flask", "BSD-3-Clause", ["src/flask"]),
    ("click", "https://github.com/pallets/click", "BSD-3-Clause", ["src/click"]),
    ("rich", "https://github.com/Textualize/rich", "MIT", ["rich"]),
    ("httpx", "https://github.com/encode/httpx", "BSD-3-Clause", ["httpx"]),
    ("attrs", "https://github.com/python-attrs/attrs", "MIT", ["src/attr", "src/attrs"]),
    ("black", "https://github.com/psf/black", "MIT", ["src/black", "src/blackd"]),
    ("scrapy", "https://github.com/scrapy/scrapy", "BSD-3-Clause", ["scrapy"]),
    ("pytest", "https://github.com/pytest-dev/pytest", "MIT", ["src/_pytest", "src/pytest"]),
    ("fastapi", "https://github.com/fastapi/fastapi", "MIT", ["fastapi"]),
]


def usable_files(repo_dir, folders, seen):
    """Returns the path and source code of every file in the folders worth keeping."""
    kept = []
    for folder in folders:
        for path in sorted((repo_dir / folder).rglob("*.py")):
            try:
                source = path.read_text(encoding="utf-8")
                ast.parse(source)
            except (UnicodeDecodeError, SyntaxError):
                continue
            if len(tokenize_code(source)) < 5 or source in seen:
                continue
            seen.add(source)
            kept.append((path.relative_to(repo_dir).as_posix(), source))
    return kept


def main(repos_dir):
    for split in ("train", "test"):
        shutil.rmtree(split, ignore_errors=True)
    rng = random.Random(SEED)
    seen = set()
    for name, _url, _license, folders in REPOS:
        files = usable_files(Path(repos_dir) / name, folders, seen)
        rng.shuffle(files)
        n_train = round(len(files) * 0.7)
        for k, (rel, source) in enumerate(files):
            dest = Path("train" if k < n_train else "test") / name / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(source, encoding="utf-8")
        print(f"{name:9} {n_train} training files, {len(files) - n_train} test files")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])