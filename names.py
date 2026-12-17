"""
File names. MGS stores no file names, only GV_StrCode() hashes of them, so the real names
come from the JoyDict project (https://github.com/Joy-Division/JoyDict), which lists the
known names of every version of the game. Point --names at a clone of it (or put it next
to mgsrip.py); without it, files are named after their hash (e.g. 4d5f.kmd).

JoyDict's mgs1/stage.dir holds, per game version, .tbl files ("4d5f.k|box_01.kmd" per
line) and .txt files (plain names), both for the whole disc and per stage folder.

names_builtin.txt (next to this file) adds the model and texture names the game's own code
refers to, from the mgs_reversing decompilation; they're used for files JoyDict doesn't know.
"""
import os
import re
from collections import Counter, defaultdict


def strcode(s):
    h = 0
    for c in s.encode("latin-1", "replace"):
        h = ((h << 5) | (h >> 11)) & 0xFFFF
        h = (h + c) & 0xFFFF
    return h


BUILTIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "names_builtin.txt")
SEARCH = ("JoyDict", os.path.join("..", "JoyDict"))


def find_joydict(explicit=None):
    cands = [explicit] if explicit else []
    here = os.path.dirname(os.path.abspath(__file__))
    cands += [os.path.join(here, s) for s in SEARCH] + [os.path.join(os.getcwd(), "JoyDict")]
    for c in cands:
        if c and os.path.isdir(os.path.join(c, "mgs1", "stage.dir")):
            return os.path.join(c, "mgs1", "stage.dir")
        if c and os.path.basename(os.path.normpath(c)) == "stage.dir" and os.path.isdir(c):
            return c
    return None


class Names:
    """(hash, ext char) -> name, preferring names listed for the same stage."""

    def __init__(self, root=None, version=None):
        self.by_stage = defaultdict(lambda: defaultdict(Counter))   # stage -> key -> names
        self.glob = defaultdict(Counter)
        self.fallback = defaultdict(Counter)                        # used when nothing else knows
        self.root = root
        if root:
            self._load(root, version)
        if os.path.isfile(BUILTIN):
            self.add_list(BUILTIN, fallback=True)

    def add_list(self, path, fallback=False):
        """Extra names: a text file with one file name (e.g. snake.kmd) per line."""
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    self._add(None, line.split("|")[-1].strip(), fallback)

    def __bool__(self):
        return bool(self.glob)

    def _add(self, stage, name, fallback=False):
        base, _, ext = name.rpartition(".")
        if not base or not ext:
            return
        key = (strcode(base), ext[0].lower())
        if fallback:
            self.fallback[key][base] += 1
            return
        self.glob[key][base] += 1
        if stage:
            self.by_stage[stage][key][base] += 1

    def _load(self, root, version):
        for dirpath, _, files in os.walk(root):
            rel = os.path.relpath(dirpath, root)
            ver = rel.split(os.sep)[0] if rel != "." else None
            for f in files:
                stem, ext = os.path.splitext(f)
                if ext not in (".tbl", ".txt"):
                    continue
                if version and ver not in (None, version) and stem != version and stem != "common":
                    continue
                stage = stem if rel != "." else None
                with open(os.path.join(dirpath, f), encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line or line.startswith(("#", ";", "//")):
                            continue
                        name = line.split("|", 1)[1] if "|" in line else line
                        name = name.strip().split()[0] if name.strip() else ""
                        if re.fullmatch(r"[\w\-.]+\.\w+", name):
                            self._add(stage, name)

    def lookup(self, fid, ext, stage=None):
        key = (fid, ext)
        if stage and stage in self.by_stage and key in self.by_stage[stage]:
            return self.by_stage[stage][key].most_common(1)[0][0]
        if key in self.glob:
            return self.glob[key].most_common(1)[0][0]
        if key in self.fallback:
            return self.fallback[key].most_common(1)[0][0]
        return None
