# COSC329 Mini-Copilot Project

Zuhaer Aziz, 75445411

Mini-Copilot is a small code completion tool for Python. It learns from the code of 10 open-source projects and suggests the next token while you type in a simple editor. I compared three kinds of models:

- Letter n-gram (n = 1 to 10), which spells out the next token one character at a time from the previous n-1 characters.
- Word n-gram (n = 1 to 10), which predicts the next token from the previous n-1 tokens.
- AST model, which predicts the next token from where the cursor is in the syntax tree, plus the previous k tokens. The syntax tree comes from parso, a parser that can handle unfinished code.

All three use Kneser-Ney smoothing. The dataset is small, so a lot of the contexts at test time never came up in training, and the smoothing makes sure an unseen token still gets a small probability instead of zero.

## Running it

It needs Python 3.11 or newer. The editor also needs tkinter, which `pip` can't install. It comes with the Python installers from python.org on Windows and macOS, and on Linux it is a separate package (`sudo apt install python3-tk` on Ubuntu and Debian). Training and testing the models doesn't need it.

From the project folder:

```
pip install -r requirements.txt
python tests.py
python run_ngrams.py
python run_ast.py
python editor.py
```

`tests.py` runs the unit tests (see Testing below) and takes a few seconds. `run_ngrams.py` and `run_ast.py` each take about 10 to 15 minutes. They don't depend on each other, so they can be run at the same time in two terminals. `run_ast.py` trains on 20,000 positions by default, which is what the results use. They save the trained models to `models/` (about 400 MB) and the results to `results/`. The test points and the AST model's training sample are picked with a fixed seed, so running them again tests the same points. The accuracy, edit distance and syntax numbers come out the same or within about 0.1 percentage points, since different numpy versions can break ties between equally likely tokens in a different order. The timings change a little from run to run. The `train/` and `test/` folders were already made by `prepare_dataset.py`, so that one doesn't need to be run again.

## Files

| File | What it does |
|---|---|
| `prepare_dataset.py` | Picked the files from the 10 projects and split them 70/30 into `train/` and `test/` |
| `dataset.py` | Loads the dataset, turns the code into tokens and picks the test points |
| `kneser_ney.py` | The n-gram counting and Kneser-Ney smoothing that all three models use |
| `models.py` | The letter, word and AST models |
| `parsing.py` | Uses parso on cut-off code to find the AST model's slot and to check syntax |
| `metrics.py` | The two metrics, accuracy and edit distance |
| `run_ngrams.py` | Trains and tests the letter and word models and saves their results |
| `run_ast.py` | Trains and tests the AST model and saves its results |
| `editor.py` | The editor with live suggestions |
| `tests.py` | Unit tests for the tokenizer, dataset, metrics, smoothing, models, syntax check, results and editor |
| `results/` | `ngram_results.csv` and `ast_results.csv` (the test results), `test_points.csv` (the 3,000 test cases), and `editor_sessions.csv` (the editor sessions) |
| `report.txt` | The full report: setup, training, the results for every model, the choice of the best model, the editor, my experience with it, and the discussion |
| `SOURCES.md` | The 10 projects, with their links, commits and licenses |

## Experiment setup

The dataset is the library code of requests, flask, click, rich, httpx, attrs, black, scrapy, pytest and fastapi, split by file into 393 training files and 169 test files.

The letter and word models are trained on every training file, and any token that only shows up once becomes `<UNK>`. The AST model is trained on a random sample of positions in the training files, because parso has to parse the code at every one. At each position the file is cut off and parso parses the code before the cut, and the model learns which token goes in that slot, for example an argument of a function call.

Every model is tested on the same 3,000 random points in the test files. At each point the file is cut right before a token, and the model only sees the code before the cut, like someone who is in the middle of typing it. Each model makes 5 guesses for the next token. Line breaks and indentation are never used as test points, since the editor types those itself.

The metrics are:

- Top-1 accuracy, how often the first guess is exactly right, and top-5 accuracy, how often the right token is somewhere in the 5 guesses.
- Edit distance, the Levenshtein distance between the first guess and the right token. It gives credit for guesses that are close, and the normalized version divides by the length of the longer token so it goes from 0 (exact) to 1 (nothing in common).
- Syntax compliance, how often the first guess still lets the code become valid Python, checked with parso.
- How long one prediction takes, in milliseconds.

## Testing

The models are tested on data they never saw in training. The test data is the 169 files in `test/`, and the 10 projects it comes from are listed in `SOURCES.md`. `dataset.py` picks 3,000 random tokens in those files with a fixed seed (329), so every model is tested on exactly the same points. These test cases are saved in `results/test_points.csv`, with the file, line and column of each one and the right answer. At each point the file is cut right before the token, and the model has to guess it from the code before the cut. The testing criteria are:

- Top-1 and top-5 accuracy: how often the right token is the first guess, or in the top 5.
- Edit distance and normalized edit distance: how close the first guess is to the right token.
- Syntax compliance: how often the first guess could still lead to valid Python, checked with parso. As a check on the checker itself, the real next token passes 99.9% of the time.
- Speed: milliseconds per prediction.

The editor was tested by typing the same small program with each of the three models (it's in `report.txt`). The criterion there is the share of keystrokes the suggestions saved, along with how many suggestions I accepted. Those sessions are in `results/editor_sessions.csv`.

### Unit tests

`python tests.py` checks that each part works, and the criterion is that every test passes. All 26 pass on Python 3.11, 3.12 and 3.13 (the editor test needs tkinter). Most use small made-up examples, so they don't need the trained models:

| Tests | What they check |
|---|---|
| Tokenizer | Line breaks and indentation become `<NEWLINE>`, `<INDENT>` and `<DEDENT>`, comments are left out, f-strings stay one token, offsets point at the token, and unfinished code doesn't crash it |
| Dataset | 393 training and 169 test files, no file in both sets, all 10 projects in both, and the test points are the same every run, are never line breaks or indents, and match `results/test_points.csv` |
| Metrics | Edit distance on known examples (kitten to sitting is 3), normalized edit distance goes from 0 to 1, and top-1 and top-5 accuracy on a small example |
| Kneser-Ney | The probabilities add up to 1 for every n and context, and tokens never seen in training still get a small probability |
| Models | The word, letter and AST models each learn the obvious next token from a tiny training set, and only suggest tokens that start with what's already typed |
| Syntax check | Valid guesses pass (`math.` then `pi`) and invalid ones fail (`def` then `(`), and the AST slot is found |
| Results | Every n and k is in the results files, the numbers are in range, and the best model is the word n-gram with n = 9 |
| Trained models | The saved models complete `isinst` to `isinstance`, and the editor gets suggestions from all three models but none inside strings or comments. These are skipped until `run_ngrams.py` and `run_ast.py` have been run, and the editor test is skipped if tkinter isn't installed |

## Results

`run_ngrams.py` saves its results to `results/ngram_results.csv`, with one row for each n of the letter and word models. `run_ast.py` saves to `results/ast_results.csv`, with one row for each k of the AST model. `report.txt` goes through these numbers, explains why the word n-gram with n = 9 is the best model, and discusses the results.

## The editor

The editor starts with the most accurate model, and the drop-down at the top switches to the others. Each model uses its best setting from the results files.

- The 5 most likely next tokens show up under the cursor. Tab accepts the highlighted one, Up and Down pick a different one, and Escape hides the list.
- If part of a token is already typed, only tokens that start with it are suggested.
- Nothing is suggested inside strings or comments.
- Enter keeps the indentation and adds a level after a colon, and Ctrl+S saves.
- The status bar shows how long the last suggestion took, the AST slot, and the share of keystrokes saved so far.

Every time I switch models or close the editor, the session is added to `results/editor_sessions.csv`, with the keystrokes, the suggestions accepted, the characters they typed and the share of keystrokes saved.

## Project status

Everything in the original plan is done:

| Feature in the plan | Where it is |
|---|---|
| Collect 10+ Python projects, document the sources, split 70/30 | `prepare_dataset.py`, `SOURCES.md`, `train/`, `test/` |
| Tokenize the code | `dataset.py` |
| Letter and word n-grams for n = 1 to 10, with smoothing | `kneser_ney.py`, `models.py`, `run_ngrams.py` |
| Test harness with accuracy and edit distance | `dataset.py` (test points), `metrics.py`, `results/test_points.csv`, `tests.py` |
| AST model using an error-tolerant parser, plus a syntax compliance check | `parsing.py`, `models.py`, `run_ast.py` |
| Results for every model, and choosing the best one | `results/`, `report.txt` |
| Editor with live suggestions, and swapping in another model | `editor.py`, `results/editor_sessions.csv` |
| Report | `report.txt` |

Known issues:

- The models only suggest one token at a time, not whole lines.
- They don't know the names used in the current file, so after `self.` they can suggest attribute names from the training projects.
- Up and Down are used by the suggestion list while it is showing, so moving between lines sometimes needs Escape first.
- Ctrl+S always saves to `untitled.py` when no file was opened.
- The AST model needs parso and is slow to train, because every training position has to be parsed.