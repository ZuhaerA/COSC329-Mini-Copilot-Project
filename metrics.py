"""The two metrics used to evaluate the models: accuracy and edit distance.

Top-1 accuracy is how often the first suggestion is exactly the right token, and
top-5 accuracy is how often the right token is somewhere in the 5 suggestions.

Edit distance is the Levenshtein distance between the first suggestion and the
right token, so the fewest single-character insertions, deletions and substitutions
it takes to turn one into the other. This gives partial credit, since "self.nam"
for "self.name" is only 1 edit away. The normalized edit distance divides it by the
length of the longer token, so it goes from 0 (exact) to 1 (nothing in common).
Tokens are only compared on their first 200 characters, so a few very long
docstrings don't slow everything down.
"""

import csv

MAX_CHARS = 200


def edit_distance(a, b):
    """Levenshtein distance, filled in one row of the table at a time."""
    a, b = a[:MAX_CHARS], b[:MAX_CHARS]
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1,
                               current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def normalized_edit_distance(guess, answer):
    if not guess:
        return 1.0
    longest = max(len(guess[:MAX_CHARS]), len(answer[:MAX_CHARS]))
    return edit_distance(guess, answer) / longest


def score(suggestion_lists, answers):
    """Averages the accuracy and edit distance over all the test points."""
    n = len(answers)
    top1 = top5 = ned = dist = 0
    for suggestions, answer in zip(suggestion_lists, answers):
        first = suggestions[0] if suggestions else ""
        top1 += first == answer
        top5 += answer in suggestions[:5]
        ned += normalized_edit_distance(first, answer)
        dist += edit_distance(first, answer)
    return {"top1_accuracy": top1 / n, "top5_accuracy": top5 / n,
            "normalized_edit_distance": ned / n, "edit_distance": dist / n}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})