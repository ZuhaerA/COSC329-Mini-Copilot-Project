"""Unit tests for each part of Mini-Copilot.

    python tests.py

The model results in results/ test how accurate the models are. These tests check
that the parts underneath them work: the tokenizer, the dataset split and test
points, the metrics, the Kneser-Ney smoothing, the three models, the parso syntax
check and the results files. Most of them use small made-up examples, so they run
in about a minute without training anything. The last group uses the trained
models in models/, and is skipped if run_ngrams.py and run_ast.py haven't been run.
"""

import csv
import unittest
from pathlib import Path

import numpy as np

from dataset import load_split, sample_test_points, tokenize_code
from kneser_ney import KneserNeyLM
from metrics import edit_distance, normalized_edit_distance, score
from models import ASTModel, LetterNGram, WordNGram, load
from parsing import FileIndex, find_slot, is_compliant

HERE = Path(__file__).resolve().parent
TOY_CODE = [
    "import os\n\nfor name in os.listdir('.'):\n    print(name)\n",
    "import sys\n\nfor line in sys.stdin:\n    print(line)\n",
    "import os\n\nfor path in os.listdir('.'):\n    print(path)\n",
] * 3


def words(code):
    return [t[1] for t in tokenize_code(code)]


def context(code):
    """The tokens before the cursor, the same way the test points are cut. The
    tokenizer adds a <NEWLINE> at the end of unfinished code, so it is taken off."""
    tokens = words(code)
    return tokens[:-1] if tokens and tokens[-1] == "<NEWLINE>" else tokens


def read_csv(name):
    with open(HERE / "results" / name, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class TestTokenizer(unittest.TestCase):
    def test_layout_tokens(self):
        self.assertEqual(words("if x:\n    y = 1\nz\n"),
                         ["if", "x", ":", "<NEWLINE>", "<INDENT>", "y", "=", "1", "<NEWLINE>",
                          "<DEDENT>", "z", "<NEWLINE>"])

    def test_comments_and_blank_lines_left_out(self):
        self.assertEqual(words("x = 1  # comment\n\n\ny = 2\n"),
                         ["x", "=", "1", "<NEWLINE>", "y", "=", "2", "<NEWLINE>"])

    def test_fstring_is_one_token(self):
        self.assertIn('f"a {b} c"', words('x = f"a {b} c"\n'))

    def test_offsets_point_at_the_token(self):
        code = "def f(a, b):\n    return a + b\n"
        for kind, text, offset in tokenize_code(code):
            if not text.startswith("<"):
                self.assertEqual(code[offset:offset + len(text)], text)

    def test_unfinished_code_does_not_crash(self):
        self.assertEqual(words("print(foo(")[:3], ["print", "(", "foo"])


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load_split(HERE, "train")
        cls.test = load_split(HERE, "test")

    def test_split_sizes(self):
        self.assertEqual((len(self.train), len(self.test)), (393, 169))

    def test_no_file_in_both_sets(self):
        train = {(f["repo"], f["path"]) for f in self.train}
        test = {(f["repo"], f["path"]) for f in self.test}
        self.assertFalse(train & test)
        self.assertFalse({f["source"] for f in self.train} & {f["source"] for f in self.test})

    def test_every_project_in_both_sets(self):
        self.assertEqual({f["repo"] for f in self.train}, {f["repo"] for f in self.test})
        self.assertEqual(len({f["repo"] for f in self.train}), 10)

    def test_test_points(self):
        points = sample_test_points(self.test, 3000)
        self.assertEqual(points, sample_test_points(self.test, 3000))  # same every run
        self.assertEqual(len(points), 3000)
        for p in points:
            kind, text, _ = self.test[p["file"]]["tokens"][p["token"]]
            self.assertIn(kind, {"NAME", "OP", "NUMBER", "STRING"})  # no line breaks or indents
            self.assertEqual(text, p["answer"])

    def test_saved_test_points_match(self):
        path = HERE / "results" / "test_points.csv"
        if not path.exists():
            self.skipTest("results/test_points.csv is made by run_ngrams.py")
        saved = [row["answer"] for row in read_csv("test_points.csv")]
        self.assertEqual(saved, [p["answer"] for p in sample_test_points(self.test, 3000)])


class TestMetrics(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance("name", "name"), 0)
        self.assertEqual(edit_distance("", "abc"), 3)
        self.assertEqual(edit_distance("self.nam", "self.name"), 1)
        self.assertEqual(edit_distance("flaw", "lawn"), edit_distance("lawn", "flaw"))

    def test_normalized_edit_distance(self):
        self.assertEqual(normalized_edit_distance("abc", "abc"), 0.0)
        self.assertEqual(normalized_edit_distance("abc", "xyz"), 1.0)
        self.assertEqual(normalized_edit_distance("", "abc"), 1.0)
        self.assertAlmostEqual(normalized_edit_distance("kitten", "sitting"), 3 / 7)

    def test_score(self):
        result = score([["a", "b"], ["x", "c"], []], ["a", "c", "d"])
        self.assertAlmostEqual(result["top1_accuracy"], 1 / 3)
        self.assertAlmostEqual(result["top5_accuracy"], 2 / 3)
        self.assertAlmostEqual(result["edit_distance"], (0 + 1 + 1) / 3)


class TestKneserNey(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.V = 12
        seq = []
        for _ in range(20):
            seq += [0] * 4 + list(rng.integers(2, 8, size=30))  # ids 8 to 11 never seen
        cls.lm = KneserNeyLM(cls.V, 4).fit(np.array(seq))

    def test_probabilities_add_up_to_one(self):
        for context in ([], [3], [3, 4], [5, 2, 7], [11, 11, 11]):
            for n in range(1, 5):
                p = self.lm.distribution(context, n)
                self.assertAlmostEqual(float(p.sum()), 1.0, places=9)
                self.assertTrue((p >= 0).all())

    def test_unseen_tokens_still_get_some_probability(self):
        p = self.lm.distribution([3, 4, 5], 4)
        self.assertTrue((p[8:] > 0).all())
        self.assertTrue((p[8:] < p[2:8].min()).all())


class TestModels(unittest.TestCase):
    def test_word_ngram(self):
        model = WordNGram().fit([words(c) for c in TOY_CODE], max_order=4)
        self.assertEqual(model.suggest(context("for name in os."), 3)[0][0], "listdir")
        self.assertEqual(model.suggest(context("for x in os."), 3, partial="list")[0][0], "listdir")
        probabilities = [p for _, p in model.suggest(context("import"), 2)]
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))

    def test_letter_ngram(self):
        model = LetterNGram().fit(TOY_CODE, max_order=6)
        self.assertEqual(model.suggest("for name in os.", 6)[0][0], "listdir")
        self.assertEqual(model.suggest("    pri", 6, partial="pri")[0][0], "print")

    def test_ast_model(self):
        token_lists = [words(c) for c in TOY_CODE]
        examples = []
        for code, tokens in zip(TOY_CODE, (tokenize_code(c) for c in TOY_CODE)):
            index = FileIndex(code, tokens)
            for i, token in enumerate(tokens):
                if token[0] in ("NAME", "OP"):
                    examples.append(([t[1] for t in tokens[max(0, i - 9):i]], find_slot(index, i), token[1]))
        model = ASTModel().fit(token_lists, examples)
        code = "import os\n\nfor name in os."
        tokens = tokenize_code(code + "listdir")
        i = max(j for j, t in enumerate(tokens) if t[1] == "listdir")
        slot = find_slot(FileIndex(code + "listdir", tokens), i)
        self.assertEqual(model.suggest(context(code), slot, 2)[0][0], "listdir")


class TestSyntaxCheck(unittest.TestCase):
    def check(self, code, guess):
        full = code + guess
        tokens = tokenize_code(full)
        i = next(i for i, t in enumerate(tokens) if t[2] >= len(code))
        return is_compliant(FileIndex(full, tokens), i, guess)

    def test_valid_guesses_pass(self):
        self.assertTrue(self.check("def area(radius):\n    return math.", "pi"))
        self.assertTrue(self.check("x = foo(", "bar"))
        self.assertTrue(self.check("for name in ", "names"))

    def test_invalid_guesses_fail(self):
        self.assertFalse(self.check("def ", "("))
        self.assertFalse(self.check("x = foo.", ")"))
        self.assertFalse(self.check("import ", "="))

    def test_slot_is_found(self):
        code = "print(foo, bar)"
        tokens = tokenize_code(code)
        slot = find_slot(FileIndex(code, tokens), 4)  # "bar", an argument of a call
        self.assertIsInstance(slot, str)
        self.assertTrue(slot)


class TestResults(unittest.TestCase):
    def test_every_model_was_tested(self):
        ngrams = read_csv("ngram_results.csv")
        for kind in ("word", "letter"):
            self.assertEqual(sorted(int(r["n"]) for r in ngrams if r["model"] == kind), list(range(1, 11)))
        self.assertEqual([int(r["k"]) for r in read_csv("ast_results.csv")], list(range(10)))

    def test_numbers_make_sense(self):
        for row in read_csv("ngram_results.csv") + read_csv("ast_results.csv"):
            top1, top5 = float(row["top1_accuracy"]), float(row["top5_accuracy"])
            self.assertLessEqual(0, top1)
            self.assertLessEqual(top1, top5)
            self.assertLessEqual(top5, 1)
            self.assertLessEqual(0, float(row["normalized_edit_distance"]))
            self.assertLessEqual(float(row["normalized_edit_distance"]), 1)

    def test_best_model_is_word_ngram_n9(self):
        rows = [r for r in read_csv("ngram_results.csv") if r["model"] in ("word", "letter")]
        rows += read_csv("ast_results.csv")
        best = max(rows, key=lambda r: float(r["top1_accuracy"]))
        self.assertEqual((best["model"], best["n"]), ("word", "9"))


@unittest.skipUnless((HERE / "models" / "ast.pkl").exists(),
                     "run run_ngrams.py and run_ast.py first to train the models")
class TestTrainedModels(unittest.TestCase):
    def test_completes_a_half_typed_word(self):
        code = "x = isinst"
        word, letter = load(HERE / "models/word.pkl"), load(HERE / "models/letter.pkl")
        self.assertEqual(word.suggest(context(code)[:-1], 9, partial="isinst")[0][0], "isinstance")
        self.assertEqual(letter.suggest(code[:-6], 10, partial="isinst")[0][0], "isinstance")

    def test_editor_suggestions(self):
        import os
        os.chdir(HERE)
        try:
            from editor import Suggester
        except ImportError:
            self.skipTest("tkinter isn't installed")
        suggester = Suggester()
        self.assertEqual(suggester.available(), ["word", "letter", "ast"])
        for kind in suggester.available():
            suggester.use(kind)
            found, partial, _ = suggester.suggest("for i in ran")
            self.assertEqual(partial, "ran")
            self.assertIn("range", [w for w, _ in found])
            self.assertEqual(suggester.suggest('s = "abc')[0], [])  # nothing inside strings
            self.assertEqual(suggester.suggest("# comm")[0], [])  # or comments


if __name__ == "__main__":
    unittest.main(verbosity=2)
