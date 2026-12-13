"""A small Python editor that suggests the next token while you type.

    python editor.py
    python editor.py some_file.py

It uses the models saved by run_ngrams.py and run_ast.py, each at its best setting
(the n or k with the highest top-1 accuracy in the results files). It starts with
the most accurate model, and the drop-down at the top switches to the others.

The 5 most likely next tokens show up under the cursor. Tab accepts the highlighted
one (or indents if there is no list), Up and Down pick a different one, and Escape
hides the list. Enter keeps the indentation and adds a level after a colon, and
Ctrl+S saves.

Every time you switch models or close the editor, the session gets added to
results/editor_sessions.csv, with the keystrokes, the suggestions accepted, the
characters they typed, the keystrokes saved and how long the suggestions took.
"""

import csv
import re
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont, ttk

from dataset import tokenize_code
from models import load

DUMMY = "__cursor__"
LABEL = {"ast": "AST model", "word": "Word n-gram", "letter": "Letter n-gram"}
SPACE_AFTER = {"def", "class", "return", "import", "from", "if", "elif", "while", "for", "in",
               "not", "and", "or", "is", "as", "with", "lambda", "yield", "raise", "assert",
               "del", "global", "await", "async", "except", ","}
STARTER = "import os\n\n\n"


def best_settings():
    """Reads the best n (or k) of each model and its top-1 accuracy from the results files."""
    best = {}
    for path, setting in (("results/ngram_results.csv", "n"), ("results/ast_results.csv", "k")):
        with open(path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["model"] not in LABEL:
                    continue
                accuracy = float(row["top1_accuracy"])
                if row["model"] not in best or accuracy > best[row["model"]][1]:
                    best[row["model"]] = (int(row[setting]), accuracy)
    return best


class Suggester:
    """Loads the saved models and gets suggestions for the code before the cursor."""

    def __init__(self):
        self.best = best_settings()
        self.models = {}
        self.kind = self.n = None

    def available(self):
        """The saved models, most accurate first."""
        saved = [k for k in self.best if Path(f"models/{k}.pkl").exists()]
        return sorted(saved, key=lambda k: -self.best[k][1])

    def label(self, kind):
        setting = "k" if kind == "ast" else "n"
        return f"{LABEL[kind]} ({setting}={self.best[kind][0]})"

    def use(self, kind):
        if kind not in self.models:
            self.models[kind] = load(f"models/{kind}.pkl")
        self.kind, self.n = kind, self.best[kind][0]

    def suggest(self, code):
        """Returns the suggestions, the half-typed token they finish, and the AST slot.
        A dummy name is put at the cursor before tokenizing, so the tokenizer also
        gives the <INDENT> or <DEDENT> before it. If the dummy doesn't come out as a
        name, the cursor is inside a string or a comment, so nothing is suggested."""
        partial = re.search(r"\w*$", code).group(0)
        before = code[:len(code) - len(partial)]
        recent = recent_code(before)
        tokens = tokenize_code(recent + DUMMY + "\n")
        at = [i for i, t in enumerate(tokens) if t[1] == DUMMY and t[2] == len(recent)]
        if not at:
            return [], partial, ""
        context = [t[1] for t in tokens[:at[0]]]
        model, slot = self.models[self.kind], ""
        if self.kind == "word":
            found = model.suggest(context, self.n, 5, partial)
        elif self.kind == "letter":
            found = model.suggest(before, self.n, 5, partial)
        else:
            from parsing import FileIndex, find_slot
            slot = find_slot(FileIndex(recent + DUMMY, tokens[:at[0] + 1]), at[0])
            found = model.suggest(context, slot, self.n, 5, partial)
        return found, partial, slot


def recent_code(code):
    """Only keeps the code from the second-to-last top-level statement onwards, so
    long files stay fast."""
    starts = [m.start() for m in re.finditer(r"^(def|class|async|@|import|from|if|for|while|with|try)\b"
                                             r"|^[A-Za-z_]\w*\s*[=:(.]", code, re.M)]
    return code[starts[-2]:] if len(starts) >= 2 else code


class Editor(tk.Tk):
    def __init__(self, suggester, path=None):
        super().__init__()
        self.suggester = suggester
        self.path = Path(path) if path else None
        self.found, self.partial, self.job = [], "", None
        self.popup_visible = False
        self.title(f"{self.path.name if self.path else 'untitled.py'} - Mini-Copilot")
        self.geometry("900x620")
        families = set(tkfont.families())
        mono = next((f for f in ("Consolas", "Menlo", "DejaVu Sans Mono") if f in families), "Courier")
        self.font = tkfont.Font(family=mono, size=12)

        bar = ttk.Frame(self, padding=6)
        bar.pack(fill="x")
        ttk.Label(bar, text="Model:").pack(side="left")
        self.labels = {suggester.label(k): k for k in suggester.available()}
        self.model_var = tk.StringVar(value=next(iter(self.labels)))
        box = ttk.Combobox(bar, textvariable=self.model_var, values=list(self.labels),
                           state="readonly", width=24)
        box.pack(side="left", padx=6)
        box.bind("<<ComboboxSelected>>", lambda e: self.switch_model())

        frame = ttk.Frame(self)
        frame.pack(fill="both", expand=True)
        self.text = tk.Text(frame, font=self.font, undo=True, wrap="none", padx=8, pady=6,
                            tabs=(self.font.measure("    "),))
        scroll = ttk.Scrollbar(frame, command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        self.popup = tk.Listbox(frame, font=self.font, height=5, activestyle="none",
                                exportselection=False, takefocus=0, background="#f5f5f5",
                                selectbackground="#cfe0ff", selectforeground="black")
        self.status = ttk.Label(self, padding=(8, 3))
        self.status.pack(fill="x")

        self.text.bind("<KeyPress>", self.on_key)
        self.text.bind("<KeyRelease>", self.on_key_release)
        self.text.bind("<Button-1>", lambda e: self.hide_popup())
        self.text.bind("<Control-s>", lambda e: (self.save(), "break")[1])
        self.popup.bind("<ButtonRelease-1>", lambda e: self.accept(self.popup.nearest(e.y)))
        self.protocol("WM_DELETE_WINDOW", self.close)

        self.switch_model(log=False)
        self.text.insert("1.0", self.path.read_text(encoding="utf-8") if self.path else STARTER)
        self.text.focus_set()

    def switch_model(self, log=True):
        if log:
            self.log_session()
        kind = self.labels[self.model_var.get()]
        self.status.configure(text="Loading model...")
        self.update_idletasks()
        self.suggester.use(kind)
        self.stats = {"model": self.model_var.get(), "start": time.time(), "keystrokes": 0,
                      "accepted": 0, "accepted_first": 0, "chars_from_suggestions": 0, "ms": []}
        self.hide_popup()
        self.update_status()
        self.text.focus_set()

    def keystrokes_saved(self):
        """1 - keys pressed / keys needed without suggestions. Each accept costs a Tab."""
        s = self.stats
        without = s["keystrokes"] + s["chars_from_suggestions"]
        return 1 - (s["keystrokes"] + s["accepted"]) / without if without else 0.0

    def log_session(self):
        s = self.stats
        if s["keystrokes"] == 0:
            return
        ms = sorted(s["ms"]) or [0]
        row = {"date": time.strftime("%Y-%m-%d %H:%M"), "model": s["model"],
               "minutes": round((time.time() - s["start"]) / 60, 1),
               "keystrokes": s["keystrokes"], "accepted": s["accepted"],
               "accepted_first_choice": s["accepted_first"],
               "chars_from_suggestions": s["chars_from_suggestions"],
               "keystrokes_saved": round(self.keystrokes_saved(), 3),
               "median_ms": round(ms[len(ms) // 2], 1)}
        log = Path("results/editor_sessions.csv")
        new_file = not log.exists()
        with open(log, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)

    def update_status(self, slot=""):
        line, col = self.text.index("insert").split(".")
        s = self.stats
        parts = [f"Ln {line}, Col {int(col) + 1}", self.model_var.get()]
        if s["ms"]:
            parts.append(f"{s['ms'][-1]:.0f} ms")
        if slot:
            parts.append(f"slot {slot}")
        parts.append(f"accepted {s['accepted']}")
        parts.append(f"keystrokes saved {self.keystrokes_saved():.0%}")
        self.status.configure(text="   |   ".join(parts))

    def on_key(self, event):
        key = event.keysym
        if self.popup_visible and key in ("Up", "Down"):
            i = self.selected() + (1 if key == "Down" else -1)
            self.select(max(0, min(i, self.popup.size() - 1)))
            return "break"
        if key == "Tab":
            if self.popup_visible:
                self.accept(self.selected())
            else:
                self.text.insert("insert", "    ")
                self.stats["keystrokes"] += 1
            return "break"
        if key == "Escape":
            self.hide_popup()
            return "break"
        if key == "Return":
            self.hide_popup()
            self.stats["keystrokes"] += 1
            line = self.text.get("insert linestart", "insert")
            indent = re.match(r"[ \t]*", line).group(0)
            if line.rstrip().endswith(":"):
                indent += "    "
            self.text.insert("insert", "\n" + indent)
            self.text.see("insert")
            self.schedule()
            return "break"
        if key == "BackSpace" or (event.char and event.char.isprintable() and not event.state & 0x4):
            self.stats["keystrokes"] += 1
        return None

    def on_key_release(self, event):
        if event.keysym in ("Left", "Right", "Home", "End", "Prior", "Next"):
            self.hide_popup()
        elif event.keysym == "BackSpace" or (event.char and event.char.isprintable()):
            self.schedule()

    def schedule(self):
        """Waits until typing stops for a moment before suggesting."""
        if self.job:
            self.after_cancel(self.job)
        self.job = self.after(60, self.update_suggestions)

    def update_suggestions(self):
        self.job = None
        start = time.time()
        try:
            self.found, self.partial, slot = self.suggester.suggest(self.text.get("1.0", "insert"))
        except Exception as error:
            self.found, slot = [], ""
            self.status.configure(text=f"Suggestion failed: {error}")
        self.stats["ms"].append((time.time() - start) * 1000)
        if self.found:
            self.show_popup()
        else:
            self.hide_popup()
        self.update_status(slot)

    def show_popup(self):
        box = self.text.bbox("insert")
        if box is None:
            return self.hide_popup()
        x, y, _, height = box
        self.popup.delete(0, "end")
        for word, prob in self.found:
            shown = word.replace("\n", " ")[:30]
            self.popup.insert("end", f" {shown:<20} {prob:6.1%} ")
        self.popup.configure(height=len(self.found), width=30)
        list_height = self.font.metrics("linespace") * len(self.found) + 6
        top = y + height if y + height + list_height < self.text.winfo_height() else y - list_height
        left = x - self.font.measure(" " * (len(self.partial) + 1))
        self.popup.place(in_=self.text, x=max(0, left), y=max(0, top))
        self.popup_visible = True
        self.select(0)

    def hide_popup(self):
        if self.popup_visible:
            self.popup.place_forget()
            self.popup_visible = False

    def selected(self):
        chosen = self.popup.curselection()
        return chosen[0] if chosen else 0

    def select(self, i):
        self.popup.selection_clear(0, "end")
        self.popup.selection_set(i)
        self.popup.see(i)

    def accept(self, i):
        if i >= len(self.found):
            return
        word = self.found[i][0]
        rest = word[len(self.partial):]
        if word in SPACE_AFTER:
            rest += " "
        self.text.insert("insert", rest)
        self.stats["accepted"] += 1
        self.stats["accepted_first"] += i == 0
        self.stats["chars_from_suggestions"] += len(rest)
        self.hide_popup()
        self.text.focus_set()
        self.schedule()

    def save(self):
        if self.path is None:
            self.path = Path("untitled.py")
        self.path.write_text(self.text.get("1.0", "end-1c"), encoding="utf-8")
        self.status.configure(text=f"Saved {self.path}")

    def close(self):
        self.log_session()
        self.destroy()


if __name__ == "__main__":
    if not (Path("results/ngram_results.csv").exists() and Path("results/ast_results.csv").exists()):
        sys.exit("Run run_ngrams.py and run_ast.py first, so there are results and models to use.")
    Editor(Suggester(), sys.argv[1] if len(sys.argv) > 1 else None).mainloop()