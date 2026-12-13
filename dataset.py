"""Loads the train and test files and turns the code into tokens.

Each token is a list of [type, text, offset]. The type is the name tokenize gives
it (NAME, OP, NUMBER, STRING, NEWLINE, INDENT or DEDENT), and line breaks and
indentation are stored as <NEWLINE>, <INDENT> and <DEDENT>. The offset is where the
token starts in the file, so the file can be cut right before it. Comments and
blank lines are left out.
"""

import csv
import io
import random
import tokenize
from pathlib import Path

SEED = 329
LAYOUT = {tokenize.NEWLINE: "<NEWLINE>", tokenize.INDENT: "<INDENT>", tokenize.DEDENT: "<DEDENT>"}
SKIPPED = {tokenize.COMMENT, tokenize.NL, tokenize.ENCODING, tokenize.ENDMARKER}
TARGET_TYPES = {"NAME", "OP", "NUMBER", "STRING"}


def tokenize_code(source):
    """Returns the tokens of the source code. If the code is unfinished, for example
    a bracket that never gets closed, it just stops there and returns what it has.
    Python 3.12 and newer split f-strings into pieces, so those get joined back
    into one STRING token."""
    line_starts = [0]
    for line in source.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))

    tokens = []
    fstring_depth, fstring_start = 0, 0
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            offset = line_starts[tok.start[0] - 1] + tok.start[1]
            name = tokenize.tok_name[tok.type]
            if name == "FSTRING_START":
                if fstring_depth == 0:
                    fstring_start = offset
                fstring_depth += 1
                continue
            if fstring_depth:
                if name == "FSTRING_END":
                    fstring_depth -= 1
                    if fstring_depth == 0:
                        end = line_starts[tok.end[0] - 1] + tok.end[1]
                        tokens.append(["STRING", source[fstring_start:end], fstring_start])
                continue
            if tok.type in SKIPPED:
                continue
            tokens.append([name, LAYOUT.get(tok.type, tok.string), offset])
    except (tokenize.TokenError, SyntaxError):
        pass
    return tokens


def load_split(data_dir, split):
    """Loads every file in the train or test folder as a dict with its repo, path,
    source code and tokens."""
    files = []
    folder = Path(data_dir) / split
    for path in sorted(folder.rglob("*.py")):
        rel = path.relative_to(folder)
        source = path.read_text(encoding="utf-8")
        files.append({"repo": rel.parts[0], "path": "/".join(rel.parts[1:]),
                      "source": source, "tokens": tokenize_code(source)})
    return files


def sample_test_points(test_files, count):
    """Picks random tokens in the test files for the models to predict. The seed is
    fixed, so every run and every model gets the same points. Line breaks and
    indentation are skipped, since the editor types those itself."""
    candidates = [(f, t) for f, file in enumerate(test_files)
                  for t, token in enumerate(file["tokens"]) if token[0] in TARGET_TYPES]
    chosen = sorted(random.Random(SEED).sample(candidates, count))
    return [{"file": f, "token": t, "answer": test_files[f]["tokens"][t][1]} for f, t in chosen]


def write_test_points(test_files, points, path):
    """Saves the test points to a CSV file, so the exact test cases can be looked at
    without running anything. Each row is the file, the line and column where the
    file gets cut, the token type and the right answer."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["point", "repo", "path", "line", "column", "token_type", "answer"])
        for j, p in enumerate(points):
            file = test_files[p["file"]]
            kind, text, offset = file["tokens"][p["token"]]
            before = file["source"][:offset]
            line = before.count("\n") + 1
            column = offset - (before.rfind("\n") + 1)
            writer.writerow([j, file["repo"], file["path"], line, column, kind, text])
