"""The three models that predict the next token.

WordNGram predicts it from the previous n-1 tokens. LetterNGram spells it out one
character at a time from the previous n-1 characters, and stops once the token is
finished. ASTModel predicts it from its slot in the syntax tree (found in
parsing.py) and the previous k tokens.

Each one has a suggest() method that returns the k most likely tokens with their
probabilities, best first. If the user has already typed the start of a token, it
is passed in as partial, and only tokens that start with it are suggested.
"""

import math
import pickle
from collections import Counter

import numpy as np

from kneser_ney import BOS, UNK, KneserNeyLM

LAYOUT_WORDS = ("<NEWLINE>", "<INDENT>", "<DEDENT>")


def build_vocab(items, min_count=2):
    """Keeps everything seen at least twice. Anything rarer becomes <UNK>, so the
    model also learns how likely an unfamiliar token is."""
    counts = Counter(items)
    return ["<BOS>", "<UNK>"] + sorted(x for x, c in counts.items() if c >= min_count)


def top_words(p, itos, blocked, k, partial=""):
    """Returns the k most likely tokens that start with partial. If part of the token
    was already typed, the probabilities are rescaled so they add up over just the
    tokens that still fit."""
    p = np.where(blocked, -1.0, p)
    order = np.argsort(-p)
    if not partial:
        return [(itos[i], float(p[i])) for i in order[:k]]
    matches = [i for i in order if p[i] > 0 and itos[i].startswith(partial) and itos[i] != partial]
    total = sum(p[i] for i in matches) or 1.0
    return [(itos[i], float(p[i] / total)) for i in matches[:k]]


def save(model, path):
    with open(path, "wb") as fh:
        pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)


class ModelUnpickler(pickle.Unpickler):
    """Loads a saved model. Models saved before kneser_ney.py was renamed from
    ngram.py still point to the old name, so this sends them to the new file."""

    def find_class(self, module, name):
        if module == "ngram":
            module = "kneser_ney"
        return super().find_class(module, name)


def load(path):
    with open(path, "rb") as fh:
        return ModelUnpickler(fh).load()


class WordNGram:
    def fit(self, token_lists, max_order=10):
        self.itos = build_vocab(t for tokens in token_lists for t in tokens)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        seq = []
        for tokens in token_lists:
            seq += [BOS] * max_order + self.ids(tokens)
        self.lm = KneserNeyLM(len(self.itos), max_order).fit(np.array(seq))
        self.blocked = np.array([w in ("<BOS>", "<UNK>") + LAYOUT_WORDS for w in self.itos])
        return self

    def ids(self, tokens):
        return [self.stoi.get(t, UNK) for t in tokens]

    def suggest(self, context_tokens, n, k=5, partial=""):
        context = self.ids(context_tokens[-(n - 1):]) if n > 1 else []
        return top_words(self.lm.distribution(context, n), self.itos, self.blocked, k, partial)


OPERATORS = ["(", ")", "[", "]", "{", "}", ",", ":", ";", ".", "@", "=", "->", "+=", "-=",
             "*=", "/=", "//=", "%=", "&=", "|=", "^=", ">>=", "<<=", "**=", ":=", "+", "-",
             "*", "/", "//", "%", "**", "<<", ">>", "&", "|", "^", "~", "<", ">", "<=",
             ">=", "==", "!="]
OP_PREFIXES = {op[:i] for op in OPERATORS for i in range(1, len(op) + 1)}


class LetterNGram:
    BEAM = 5
    MAX_LEN = 40

    def fit(self, texts, max_order=10):
        self.itos = build_vocab(ch for text in texts for ch in text)
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        seq = []
        for text in texts:
            seq += [BOS] * max_order + self.ids(text)
        self.lm = KneserNeyLM(len(self.itos), max_order).fit(np.array(seq))
        real = np.arange(len(self.itos)) > UNK
        self.word_chars = real & np.array([c.isalnum() or c == "_" for c in self.itos])
        self.first_chars = real & np.array([c.isalnum() or c in "_'\"" or c in OP_PREFIXES
                                            for c in self.itos])
        self.any_char = real
        return self

    def ids(self, text):
        return [self.stoi.get(c, UNK) for c in text]

    def _rules(self, word):
        """Returns which characters can come next in the word, and which ones would
        show the word is finished. Strings are finished by their closing quote
        instead, which suggest() checks for."""
        if not word:
            return self.first_chars, None
        if word[0] in "'\"":
            return self.any_char, None
        if word[0].isalnum() or word[0] == "_":
            return self.word_chars, self.any_char & ~self.word_chars
        extend = self.any_char & np.array([word + c in OP_PREFIXES for c in self.itos])
        finish = self.any_char & ~extend if word in OPERATORS else None
        return extend, finish

    def suggest(self, prefix_text, n, k=5, partial=""):
        """Beam search. The 5 most likely partial words are grown one character at a
        time, and a finished word is scored by the probability of its characters
        times the probability that the next character ends it."""
        beams = [(0.0, partial)]
        finished = {}
        for _ in range(self.MAX_LEN):
            candidates = []
            for logp, word in beams:
                text = prefix_text + word
                p = self.lm.distribution(self.ids(text[-(n - 1):]) if n > 1 else [], n)
                extend, finish = self._rules(word)
                if finish is not None and p[finish].sum() > 0:
                    keep_best(finished, word, logp + math.log2(p[finish].sum()))
                for i in np.argsort(-np.where(extend, p, 0))[:self.BEAM]:
                    if not extend[i] or p[i] <= 0:
                        continue
                    new_word, new_logp = word + self.itos[i], logp + math.log2(p[i])
                    is_closed_string = (new_word[0] in "'\"" and len(new_word) >= 2
                                        and new_word[-1] == new_word[0])
                    if is_closed_string:
                        keep_best(finished, new_word, new_logp)
                    else:
                        candidates.append((new_logp, new_word))
            beams = sorted(candidates, reverse=True)[:self.BEAM]
            best_done = sorted(finished.values(), reverse=True)
            if not beams or (len(best_done) >= k and beams[0][0] <= best_done[k - 1]):
                break
        found = [(w, s) for w, s in finished.items() if w != partial]
        found.sort(key=lambda ws: -ws[1])
        return [(w, 2 ** s) for w, s in found[:k]]


def keep_best(scores, word, logp):
    if word and logp > scores.get(word, -math.inf):
        scores[word] = logp


class ASTModel:
    """P(next token | slot, previous k tokens), with Kneser-Ney smoothing.

    Each training example is stored as [9 previous tokens, slot, answer]. The slot
    sits right before the answer, so when the model backs off to a shorter context
    it drops the oldest tokens first and keeps the slot. k = 0 means it only uses
    the slot.
    """
    MAX_PREV = 9

    def fit(self, all_train_tokens, examples):
        """examples is a list of (previous tokens, slot, answer)."""
        words = build_vocab(t for tokens in all_train_tokens for t in tokens)
        slots = sorted({slot for _, slot, _ in examples})
        self.itos = words + ["<SLOT>" + s for s in slots]
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        order = self.MAX_PREV + 2
        seq, learn = [], []
        for previous, slot, answer in examples:
            context = self.ids(previous[-self.MAX_PREV:])
            context = [BOS] * (self.MAX_PREV - len(context)) + context
            seq += [BOS] * order + context + [self.slot_id(slot), self.stoi.get(answer, UNK)]
            learn += [False] * (order + self.MAX_PREV + 1) + [True]
        self.lm = KneserNeyLM(len(self.itos), order).fit(np.array(seq), np.array(learn))
        self.blocked = np.array([w in ("<BOS>", "<UNK>") + LAYOUT_WORDS or w.startswith("<SLOT>")
                                 for w in self.itos])
        return self

    def ids(self, tokens):
        return [self.stoi.get(t, UNK) for t in tokens]

    def slot_id(self, slot):
        return self.stoi.get("<SLOT>" + slot, UNK)

    def suggest(self, context_tokens, slot, k_prev, k=5, partial=""):
        context = self.ids(context_tokens[-k_prev:]) if k_prev else []
        p = self.lm.distribution(context + [self.slot_id(slot)], k_prev + 2)
        return top_words(p, self.itos, self.blocked, k, partial)