"""Parses code that is cut off at the cursor, using the error-tolerant parser parso.

Code that is cut off in the middle of a statement isn't valid Python, so ast.parse
won't accept it. parso parses it anyway. Where the code breaks it adds error_node
and error_leaf nodes and keeps going, and the error ends up at the first token that
doesn't fit the grammar. This is used for two things:

is_compliant() checks a suggestion. The suggested token is added at the cursor and
the code is parsed. If the only errors are at the very end, the code is just
unfinished and could still become valid. If there is an error before that, the
suggestion can't be right at that spot, no matter what gets typed next.

find_slot() finds where the next token goes in the syntax tree, which is what the
AST model uses. parso puts an unfinished statement into one flat error_node, so the
missing syntax gets filled in first. The open brackets are closed, a few fillers
like ":", "= _" and "in _:" are tried, and an indented "pass" is added after a
colon. A placeholder name "_" goes at the cursor, and if it fits, the slot is the
type of its parent and grandparent, like "H:arglist<trailer" for an argument of a
function call. If a name can't go there, like right after "foo" where "(" or "."
usually comes next, the slot describes the last token before the cursor instead,
like "A:name<atom_expr<expr_stmt".

Only the current statement and the 30 lines before it get parsed, so each parse
stays fast. Real code is always valid, so any error the code before the cursor
already has on its own (from being cut out of the file, or from syntax newer than
parso knows) is ignored.
"""

import bisect
import re
import sys

import parso

LAYOUT = {"<NEWLINE>", "<INDENT>", "<DEDENT>"}
CLOSER = {"(": ")", "[": "]", "{": "}"}
CONTEXT_LINES = 30
MAX_CHUNK = 5000
FILLERS = ["", ":", " _:", " = _", ": _", " in _:", " else _", "():", " _"]


def load_grammar():
    here = f"{sys.version_info.major}.{sys.version_info.minor}"
    for version in (here, "3.13", "3.12", "3.11", "3.10"):
        try:
            return parso.load_grammar(version=version)
        except Exception:
            continue
    raise RuntimeError("this parso version has no grammar for Python 3.10 or newer")


GRAMMAR = load_grammar()


def parse(code):
    """Parses the code and also returns where each line starts."""
    module = GRAMMAR.parse(code, error_recovery=True)
    offsets = [0]
    for line in parso.split_lines(code, keepends=True):
        offsets.append(offsets[-1] + len(line))
    return module, offsets


def to_index(pos, offsets):
    """Turns a parso (line, column) position into a character index."""
    line, col = pos
    return (offsets[line - 1] if line - 1 < len(offsets) else offsets[-1]) + col


def to_position(index, offsets):
    line = bisect.bisect_right(offsets, index) - 1
    return line + 1, index - offsets[line]


def find_errors(module, offsets):
    """Returns every place parso had to recover from an error, as (index, kind). An
    error_node ends where parsing failed, so its error is put at the token right
    after it, which is the token that didn't fit."""
    errors = set()
    stack = [module]
    while stack:
        node = stack.pop()
        if node.type == "error_leaf":
            errors.add((to_index(node.start_pos, offsets), "leaf"))
        elif node.type == "error_node":
            nxt = node.get_next_leaf()
            pos = nxt.start_pos if nxt is not None else node.end_pos
            errors.add((to_index(pos, offsets), "node"))
            stack.extend(node.children)
        elif hasattr(node, "children"):
            stack.extend(node.children)
    return errors


def can_continue(text, ignore):
    """True if the text could still become valid Python, meaning parso finds no
    error before the end of it (other than the ones in ignore)."""
    module, offsets = parse(text + "\n")
    return not any(e[0] < len(text) and e not in ignore for e in find_errors(module, offsets))


class FileIndex:
    """Works out once per file which brackets are open before each token and where
    each statement starts."""

    def __init__(self, source, tokens):
        self.source = source
        self.tokens = tokens
        self.line_offsets = [0] + [m.end() for m in re.finditer("\n", source)]
        self.open_brackets = []
        self.statement_of = []
        self.statement_starts = []
        stack, start, new_statement = "", 0, True
        for i, (kind, text, _) in enumerate(tokens):
            self.open_brackets.append(stack)
            if text in LAYOUT:
                new_statement = new_statement or text == "<NEWLINE>"
                self.statement_of.append(start)
                continue
            if new_statement:
                start, new_statement = i, False
                self.statement_starts.append(i)
            self.statement_of.append(start)
            if kind == "OP" and text in CLOSER:
                stack += text
            elif kind == "OP" and text in ")]}" and stack:
                stack = stack[:-1]
        self.start_offsets = [tokens[s][2] for s in self.statement_starts]
        self.ignore_cache = {}

    def indent_of(self, i):
        off = self.tokens[i][2]
        indent = self.source[self.source.rfind("\n", 0, off) + 1:off]
        return indent if not indent.strip() else ""

    def chunk(self, i):
        """Returns the code before token i that gets parsed: its statement and up to
        30 lines before it, moved left so the least indented statement starts at
        column 0. It also returns the open brackets and the current indentation."""
        cursor = self.tokens[i][2]
        current = self.statement_of[i]
        line = bisect.bisect_right(self.line_offsets, cursor) - 1
        earliest = self.line_offsets[max(0, line - CONTEXT_LINES)]
        first = bisect.bisect_left(self.start_offsets, earliest)
        last = max(0, bisect.bisect_right(self.start_offsets, self.tokens[current][2]) - 1)
        first = min(first, last)
        begin_tok = self.statement_starts[first] if self.statement_starts else i
        begin = self.source.rfind("\n", 0, self.tokens[begin_tok][2]) + 1
        indents = [self.indent_of(s) for s in self.statement_starts[first:last + 1]] or [""]
        shift = min(indents, key=len)
        lines = self.source[begin:cursor].split("\n")
        text = "\n".join(l[len(shift):] if l.startswith(shift) else l for l in lines)
        if len(text) > MAX_CHUNK:
            cut = text.find("\n", len(text) - MAX_CHUNK)
            text = text[cut + 1:] if cut >= 0 else text[-MAX_CHUNK:]
        return text, self.open_brackets[i], self.indent_of(current)[len(shift):]

    def errors_to_ignore(self, i, text):
        """The errors the code before the cursor already has on its own."""
        if i not in self.ignore_cache:
            module, offsets = parse(text + "\n")
            self.ignore_cache[i] = {e for e in find_errors(module, offsets) if e[0] < len(text)}
        return self.ignore_cache[i]


def fill_in(text, brackets, indent, ignore):
    """Adds the missing syntax after the text and parses it. Returns None if the
    text itself can't continue. If none of the fillers parse cleanly, it returns
    the tree from the first try, since parso builds one anyway."""
    closers = "".join(CLOSER[b] for b in reversed(brackets))
    first_try = None
    for inside in ("", " _"):
        for after in FILLERS:
            code = text + inside + closers + after
            if code.rstrip().endswith(":"):
                code += "\n" + indent + "    pass"
            module, offsets = parse(code + "\n")
            errors = [e for e in find_errors(module, offsets) if e not in ignore]
            if any(e[0] < len(text) for e in errors):
                return None
            if not errors:
                return module, offsets
            if first_try is None:
                first_try = (module, offsets)
    return first_try


def parents(leaf, levels=2):
    types, node = [], leaf.parent
    while node is not None and len(types) < levels:
        types.append(node.type)
        node = node.parent
    return "<".join(types)


def find_slot(index, i):
    """Returns the slot for token i (explained at the top of this file)."""
    text, brackets, indent = index.chunk(i)
    ignore = index.errors_to_ignore(i, text)

    hole = text + ("_" if not text or text[-1] in " \t\n" else " _")
    result = fill_in(hole, brackets, indent, ignore)
    if result is not None:
        module, offsets = result
        pos = to_position(len(hole) - 1, offsets)
        try:
            leaf = module.get_leaf_for_position(pos)
        except ValueError:
            leaf = None
        if leaf is not None and leaf.type == "name" and leaf.value == "_" and leaf.start_pos == pos:
            return "H:" + parents(leaf)

    result = fill_in(text, brackets, indent, ignore)
    if result is None:
        return "FAIL"
    module, offsets = result
    leaf = module.get_last_leaf()
    while leaf is not None and (leaf.type == "endmarker" or to_index(leaf.end_pos, offsets) > len(text)):
        leaf = leaf.get_previous_leaf()
    if leaf is None:
        return "A:?"
    name = leaf.value if leaf.type in ("operator", "keyword") else leaf.type
    return f"A:{name}<{parents(leaf)}"


def is_compliant(index, i, word):
    """True if the word can be typed at token i and the code can still be valid."""
    if not word:
        return False
    text = index.chunk(i)[0]
    needs_space = text and (text[-1].isalnum() or text[-1] in "_'\"") and (word[0].isalnum() or word[0] in "_'\"")
    return can_continue(text + (" " if needs_space else "") + word, index.errors_to_ignore(i, text))