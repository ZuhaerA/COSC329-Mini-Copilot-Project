"""An n-gram model with interpolated Kneser-Ney smoothing.

It works on lists of integer ids, so the same class is used for the letter model
(one id per character), the word model (one id per token) and the AST model.
fit() counts every n-gram length from 1 to 10 at once, so the models for n = 1 to
10 are really the same trained model, just asked with a different n.

The smoothing works like this:

    P_n(w | c) = max(count(c, w) - D, 0) / count(c)
                 + D * types(c) / count(c) * P_{n-1}(w | c without its oldest item)

count(c, w) is how often w came after the context c, count(c) is how often c came
up, types(c) is how many different items came after c, and D is a discount between
0 and 1. The longest context uses the raw counts, and every shorter one uses
continuation counts instead (how many different contexts the n-gram shows up in),
which is what makes it Kneser-Ney. It ends with 1/V for every item, so a word that
never came after a context still gets a small probability. If a context never came
up at all, that length is skipped. D is worked out from the data for each length as
n1 / (n1 + 2 * n2), where n1 and n2 are the number of n-grams seen once and twice.

Python dictionaries would need several GB of memory for the 10-gram letter model,
so each context is hashed into one 64-bit number and the counts are kept in sorted
NumPy arrays, which are searched with np.searchsorted.
"""

import numpy as np

BOS = 0
UNK = 1

MULTIPLIER = 0x9E3779B97F4A7C15
MASK = (1 << 64) - 1


def power(j):
    return pow(MULTIPLIER, j, 1 << 64)


class CountTable:
    """The counts for all the n-grams of one length."""

    def __init__(self, contexts, words, raw, cont):
        new_context = np.ones(len(contexts), dtype=bool)
        new_context[1:] = contexts[1:] != contexts[:-1]
        starts = np.flatnonzero(new_context)
        self.keys = contexts[starts]
        self.ptr = np.append(starts, len(contexts))
        self.next_ids = words
        self.raw, self.cont = raw, cont
        self.raw_total = np.add.reduceat(raw.astype(np.int64), starts)
        self.cont_total = np.add.reduceat(cont.astype(np.int64), starts)
        self.types = np.diff(self.ptr)
        self.d_raw, self.d_cont = discount(raw), discount(cont)

    def find(self, key):
        """Returns where a context is in the table, or -1 if it was never seen."""
        k = int(np.searchsorted(self.keys, np.uint64(key)))
        return k if k < len(self.keys) and int(self.keys[k]) == key else -1


def discount(counts):
    n1, n2 = int((counts == 1).sum()), int((counts == 2).sum())
    return min(max(n1 / (n1 + 2 * n2), 0.1), 0.95) if n1 else 0.5


def count_pairs(contexts, words):
    """Returns each different (context, word) pair, sorted, and how often it came up."""
    order = np.lexsort((words, contexts))
    c, w = contexts[order], words[order]
    new = np.ones(len(c), dtype=bool)
    new[1:] = (c[1:] != c[:-1]) | (w[1:] != w[:-1])
    starts = np.flatnonzero(new)
    return c[starts], w[starts], np.diff(np.append(starts, len(c))).astype(np.int32)


class KneserNeyLM:
    def __init__(self, vocab_size, max_order=10):
        self.V = vocab_size
        self.max_order = max_order
        self.tables = []

    def fit(self, seq, targets=None):
        """seq is one long list of ids, with max_order BOS ids before each file.
        targets can mark which positions to learn (the AST model only learns the
        last one of each example); by default it learns every position."""
        seq = np.asarray(seq, dtype=np.int64)
        learn = seq != BOS if targets is None else (seq != BOS) & np.asarray(targets)
        positions = np.flatnonzero(learn)
        words = seq[positions]

        hashes = np.zeros(len(seq), dtype=np.uint64)
        for j in range(self.max_order):
            longer = self._extend(hashes, seq, j + 1)
            contexts = hashes[positions]
            c, w, raw = count_pairs(contexts, words)
            with_previous = longer[positions] * np.uint64(MULTIPLIER) + (words + 1).astype(np.uint64)
            _, first = np.unique(with_previous, return_index=True)
            _, _, cont = count_pairs(contexts[first], words[first])
            assert len(cont) == len(raw)
            self.tables.append(CountTable(c, w, raw, cont))
            hashes = longer
        return self

    @staticmethod
    def _extend(hashes, seq, j):
        """Hashes the j ids before each position, building on the hash of the j-1 ids."""
        older = np.zeros(len(seq), dtype=np.uint64)
        older[j:] = (seq[:-j] + 1).astype(np.uint64)
        return older * np.uint64(power(j - 1)) + hashes

    def distribution(self, context_ids, n):
        """Returns P_n(next | context) for every id as a NumPy array."""
        context = list(context_ids[-(n - 1):]) if n > 1 else []
        context = [BOS] * (n - 1 - len(context)) + context
        p = np.full(self.V, 1.0 / self.V)
        key = 0
        for j in range(n):
            if j > 0:
                key = ((int(context[-j]) + 1) * power(j - 1) + key) & MASK
            table = self.tables[j]
            k = table.find(key)
            if k < 0:
                continue
            longest = j == n - 1
            counts = table.raw if longest else table.cont
            total = (table.raw_total if longest else table.cont_total)[k]
            d = table.d_raw if longest else table.d_cont
            s, e = table.ptr[k], table.ptr[k + 1]
            p = p * (d * table.types[k] / total)
            p[table.next_ids[s:e]] += np.maximum(counts[s:e] - d, 0) / total
        return p