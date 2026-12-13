"""Trains and tests the letter and word n-gram models for n = 1 to 10.

    python run_ngrams.py

Both models are trained on every file in train/. For testing, each test file is cut
right before one of the test points, and the model guesses the next token from the
code before the cut. The word model uses the previous n-1 tokens and the letter
model uses the previous n-1 characters.

For every model and n, this saves the top-1 and top-5 accuracy, the edit distance,
how often the first guess is still valid Python, and how long a prediction takes to
results/ngram_results.csv. The test points themselves are saved to
results/test_points.csv. The trained models are saved in models/ for the editor.
It takes about 10 to 15 minutes.
"""

import argparse
import time
from pathlib import Path

from dataset import load_split, sample_test_points, write_test_points
from metrics import score, write_csv
from models import LetterNGram, WordNGram, save
from parsing import FileIndex, is_compliant


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=3000, help="number of test points")
    args = parser.parse_args()
    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    print("Loading the dataset...", flush=True)
    train, test = load_split(".", "train"), load_split(".", "test")
    points = sample_test_points(test, args.points)
    answers = [p["answer"] for p in points]
    print(f"{len(train)} training files, {len(test)} test files, {len(points)} test points")
    write_test_points(test, points, "results/test_points.csv")

    start = time.time()
    word = WordNGram().fit([[t[1] for t in f["tokens"]] for f in train])
    letter = LetterNGram().fit([f["source"] for f in train])
    save(word, "models/word.pkl")
    save(letter, "models/letter.pkl")
    print(f"Trained and saved both models in {time.time() - start:.0f}s")

    word_contexts = [[t[1] for t in test[p["file"]]["tokens"][:p["token"]]] for p in points]
    letter_contexts = [test[p["file"]]["source"][:test[p["file"]]["tokens"][p["token"]][2]]
                       for p in points]

    indexes, checked = {}, {}

    def compliant(point_number, guess):
        if (point_number, guess) not in checked:
            p = points[point_number]
            if p["file"] not in indexes:
                indexes[p["file"]] = FileIndex(test[p["file"]]["source"], test[p["file"]]["tokens"])
            checked[(point_number, guess)] = is_compliant(indexes[p["file"]], p["token"], guess)
        return checked[(point_number, guess)]

    print("Checking the syntax of the real next tokens...", flush=True)
    truth = sum(compliant(j, a) for j, a in enumerate(answers)) / len(points)
    print(f"The real next token passes the syntax check at {truth:.1%} of the test points")

    rows = []
    for name, model, contexts in (("word", word, word_contexts), ("letter", letter, letter_contexts)):
        for n in range(1, 11):
            start = time.time()
            guesses = [[w for w, _ in model.suggest(c, n, 5)] for c in contexts]
            ms = (time.time() - start) * 1000 / len(points)
            row = {"model": name, "n": n, **score(guesses, answers)}
            firsts = [g[0] if g else "" for g in guesses]
            row["syntax_compliance"] = sum(compliant(j, w) for j, w in enumerate(firsts)) / len(points)
            row["ms_per_prediction"] = ms
            rows.append(row)
            print(f"{name:6} n={n:2}  top-1 {row['top1_accuracy']:.1%}  top-5 {row['top5_accuracy']:.1%}  "
                  f"edit distance {row['edit_distance']:.2f} (normalized {row['normalized_edit_distance']:.3f})  "
                  f"valid syntax {row['syntax_compliance']:.1%}  {ms:.1f} ms")
    rows.append({"model": "true next word", "n": "", "top1_accuracy": 1.0, "top5_accuracy": 1.0,
                 "normalized_edit_distance": 0.0, "edit_distance": 0.0,
                 "syntax_compliance": truth, "ms_per_prediction": ""})
    write_csv("results/ngram_results.csv", rows)
    print("Saved results/ngram_results.csv")


if __name__ == "__main__":
    main()