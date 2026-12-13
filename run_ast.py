"""Trains and tests the AST model.

    python run_ast.py --train-positions 20000

For training, it picks random positions in the training files. At each one the file
is cut off, parso parses the code before the cut, and the slot where the next token
goes is saved. The model then learns P(next token | slot, previous k tokens). Parsing
is slow, so only a sample of positions is used (20,000 unless --train-positions says
otherwise).

It is tested on the same test points as run_ngrams.py and scored the same way, for
k = 0 to 9 previous tokens, where k = 0 means only the slot is used. The results are
saved to results/ast_results.csv and the model to models/ast.pkl.
"""

import argparse
import random
import time
from collections import defaultdict
from pathlib import Path

from dataset import SEED, TARGET_TYPES, load_split, sample_test_points
from metrics import score, write_csv
from models import ASTModel, save
from parsing import FileIndex, find_slot, is_compliant


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-positions", type=int, default=20000)
    parser.add_argument("--points", type=int, default=3000, help="number of test points")
    args = parser.parse_args()
    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    print("Loading the dataset...", flush=True)
    train, test = load_split(".", "train"), load_split(".", "test")
    points = sample_test_points(test, args.points)
    answers = [p["answer"] for p in points]

    candidates = [(f, t) for f, file in enumerate(train)
                  for t, token in enumerate(file["tokens"]) if token[0] in TARGET_TYPES]
    sample = random.Random(SEED).sample(candidates, min(args.train_positions, len(candidates)))
    by_file = defaultdict(list)
    for f, t in sample:
        by_file[f].append(t)

    print(f"Parsing {len(sample)} training positions with parso...", flush=True)
    examples, start = [], time.time()
    for f, positions in by_file.items():
        tokens = train[f]["tokens"]
        index = FileIndex(train[f]["source"], tokens)
        for t in positions:
            previous = [tok[1] for tok in tokens[max(0, t - 9):t]]
            examples.append((previous, find_slot(index, t), tokens[t][1]))
            if len(examples) % 500 == 0 or len(examples) == len(sample):
                elapsed = time.time() - start
                left = elapsed / len(examples) * (len(sample) - len(examples))
                print(f"  {len(examples)}/{len(sample)} positions, {elapsed / len(examples) * 1000:.0f} ms each, "
                      f"about {left / 60:.0f} min left", flush=True)

    model = ASTModel().fit([[t[1] for t in f["tokens"]] for f in train], examples)
    save(model, "models/ast.pkl")
    print(f"Trained and saved the AST model ({len({s for _, s, _ in examples})} different slots)")

    print(f"Finding the slot at {len(points)} test points...", flush=True)
    indexes = {}
    slots, slot_ms = [], 0.0
    for p in points:
        if p["file"] not in indexes:
            indexes[p["file"]] = FileIndex(test[p["file"]]["source"], test[p["file"]]["tokens"])
        start = time.time()
        slots.append(find_slot(indexes[p["file"]], p["token"]))
        slot_ms += (time.time() - start) * 1000
    slot_ms /= len(points)
    contexts = [[t[1] for t in test[p["file"]]["tokens"][:p["token"]]] for p in points]

    checked = {}

    def compliant(j, guess):
        if (j, guess) not in checked:
            p = points[j]
            checked[(j, guess)] = is_compliant(indexes[p["file"]], p["token"], guess)
        return checked[(j, guess)]

    print("Testing k = 0 to 9...", flush=True)
    rows = []
    for k in range(ASTModel.MAX_PREV + 1):
        start = time.time()
        guesses = [[w for w, _ in model.suggest(c, s, k, 5)] for c, s in zip(contexts, slots)]
        ms = slot_ms + (time.time() - start) * 1000 / len(points)
        row = {"model": "ast", "k": k, **score(guesses, answers)}
        firsts = [g[0] if g else "" for g in guesses]
        row["syntax_compliance"] = sum(compliant(j, w) for j, w in enumerate(firsts)) / len(points)
        row["ms_per_prediction"] = ms
        rows.append(row)
        print(f"ast k={k}  top-1 {row['top1_accuracy']:.1%}  top-5 {row['top5_accuracy']:.1%}  "
              f"edit distance {row['edit_distance']:.2f} (normalized {row['normalized_edit_distance']:.3f})  "
              f"valid syntax {row['syntax_compliance']:.1%}  {ms:.1f} ms")
    write_csv("results/ast_results.csv", rows)
    print("Saved results/ast_results.csv")


if __name__ == "__main__":
    main()