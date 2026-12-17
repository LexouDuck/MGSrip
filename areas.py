"""
Area names, read from the game's own stage scripts (.gcx). When Snake enters an area the
game shows its name as a caption, e.g. "- Tank hangar -" (stage s02a) or "- Cell -"
(s03a); that text is a string in the stage's script.

.gcx scripts are big-endian; a string is stored as the byte 0x07, a length byte, then
the text (ending with 0). Text is ASCII, or the game's 2-byte encoding where 0x80 xx is
the ASCII character xx. Strings in other encodings (e.g. the Japanese version's) are
skipped, so those stages keep their number only.
"""
import re
from collections import OrderedDict

CAPTION = re.compile(r"^-\s*([A-Za-z][^-]*?)\s*-$")
STAGE_CODE = re.compile(r"^[a-z]?(\d\d[a-z])")


def _decode(b):
    out, i = [], 0
    while i < len(b):
        c = b[i]
        if c == 0:
            break
        if c == 0x80 and i + 1 < len(b) and 0x20 <= b[i + 1] < 0x7F:
            out.append(chr(b[i + 1]))
            i += 2
        elif 0x20 <= c < 0x7F:
            out.append(chr(c))
            i += 1
        else:
            return None
    return "".join(out)


def script_strings(data):
    """Every string of a .gcx script (that decodes as text), in file order."""
    out, i, n = [], 0, len(data)
    while True:
        i = data.find(b"\x07", i)
        if i < 0 or i + 2 > n:
            return out
        ln = data[i + 1]
        end = i + 2 + ln
        if 2 <= ln <= 80 and end <= n and data[end - 1] == 0:
            s = _decode(data[i + 2:end])
            if s:
                out.append(s)
                i = end
                continue
        i += 1


def captions(data):
    """Area captions ("- Tank hangar -" -> "Tank hangar") of a .gcx script."""
    out = []
    for s in script_strings(data):
        m = CAPTION.match(s)
        if m and m.group(1) not in out:
            out.append(m.group(1))
    return out


class Areas:
    """Area name of each stage that has one, and of each map number (02a -> s02a's)."""

    def __init__(self, stages):
        self.by_stage = OrderedDict()
        for _, sname, files in stages:
            for f in files:
                if f.ext == "g":
                    for c in captions(f.data):
                        self.by_stage.setdefault(sname, c)

    def stage(self, sname):
        return self.by_stage.get(sname, "")

    def map(self, code):
        """Name of the area of map number `code` (e.g. "02a"): from stage s<code>, else any
        stage with that number (d02a, s02a1...)."""
        if ("s" + code) in self.by_stage:
            return self.by_stage["s" + code]
        for sname, c in self.by_stage.items():
            m = STAGE_CODE.match(sname)
            if m and m.group(1) == code:
                return c
        return ""
