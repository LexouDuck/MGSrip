"""
Read Metal Gear Solid (PS1) STAGE.DIR archives.

Layout (little-endian, 2048-byte sectors):

    u32 table_size                          bytes of the stage table that follows
    { char name[8]; u32 sector } * N        one entry per stage ("init", "s01a", ...),
                                            sector = start of the stage block in the file

Each stage block starts with a header ("data.cnf" in binary form):

    u8  header_sectors, u8 pad, u16 block_sectors
    { u16 id; u8 region; u8 ext; u32 size } ...  terminated by region == 0

followed (from sector `header_sectors`) by the data. Regions:
    'n' nocache / 'r' resident:  one file of `size` bytes (usually a .dar archive), then
                                 padding to the next sector
    's' sound:                   same (stage overlay .bin, .wvx/.mdx/.efx sound banks)
    'c' cache:                   a run of tags whose `size` is the file's offset inside the
                                 run; a closing tag with ext 0xFF holds the run's total size

A .dar archive is a plain sequence of { u16 id; u16 ext; u32 size; data[size] }.
File ids are GV_StrCode() hashes of the base name; ext is the first letter of the
extension ('k' = .kmd model, 'p' = .pcx texture, 'z' = .zmd model pack, 'o' = .oar ...).
"""
import os
import re
import struct

SECTOR = 2048
REGIONS = {ord("n"): "nocache", ord("r"): "resident", ord("s"): "sound", ord("c"): "cache"}
EXT_NAMES = {
    "a": "aar", "b": "bin", "c": "con", "d": "dar", "e": "efx", "g": "gcx", "h": "hzm",
    "i": "img", "k": "kmd", "l": "lit", "m": "mdx", "n": "nar", "o": "oar", "p": "pcx",
    "r": "rar", "s": "sgt", "w": "wvx", "z": "zmd",
}


def ext_name(c):
    return EXT_NAMES.get(c, c if c.isalnum() else "x%02x" % ord(c))


class StageFile:
    """One file of a stage. key = (id, ext char)."""
    __slots__ = ("stage", "id", "ext", "region", "container", "data")

    def __init__(self, stage, fid, ext, region, container, data):
        self.stage, self.id, self.ext, self.region = stage, fid, ext, region
        self.container, self.data = container, data

    @property
    def key(self):
        return self.id, self.ext

    def default_name(self):
        return "%04x.%s" % (self.id, ext_name(self.ext))

    def __repr__(self):
        return "<%s/%s %s %d bytes>" % (self.stage, self.default_name(), self.region, len(self.data))


class Source:
    """Random access to the bytes of STAGE.DIR, either a plain file or a file inside a disc
    image (read through discimage.DiscImage)."""

    def __init__(self, path=None, disc=None, lba=0, size=0, label=None):
        self.disc, self.lba = disc, lba
        if disc is None:
            self.f = open(path, "rb")
            self.size = os.path.getsize(path)
            self.label = label or path
        else:
            self.f = None
            self.size = size
            self.label = label or "%s:STAGE.DIR" % disc.path

    def read(self, off, n):
        n = max(0, min(n, self.size - off))
        if self.f is not None:
            self.f.seek(off)
            return self.f.read(n)
        first = off // SECTOR
        last = (off + n + SECTOR - 1) // SECTOR
        data = self.disc.read_sectors(self.lba + first, last - first)
        start = off - first * SECTOR
        return data[start:start + n]

    def close(self):
        if self.f is not None:
            self.f.close()


def read_dar(data, stage, region, container, warn):
    out, p = [], 0
    while p + 8 <= len(data):
        fid, ext, size = struct.unpack_from("<HHI", data, p)
        if size == 0 and fid == 0 and ext == 0:      # zero padding at the end
            break
        if ext > 0x7F or size > len(data) - p - 8:
            warn("%s: %s: bad .dar entry at 0x%x (id %04x ext %02x size %d), rest skipped"
                 % (stage, container, p, fid, ext, size))
            break
        out.append(StageFile(stage, fid, chr(ext), region, container, data[p + 8:p + 8 + size]))
        p += 8 + size
    return out


class StageDir:
    def __init__(self, source, warn=print):
        self.src, self.warn = source, warn
        head = source.read(0, 4)
        (tsize,) = struct.unpack("<I", head)
        if tsize == 0 or tsize % 12 or tsize > SECTOR * 8:
            raise ValueError("%s: doesn't look like STAGE.DIR (table size %d)" % (source.label, tsize))
        table = source.read(4, tsize)
        self.stages = []
        for i in range(tsize // 12):
            name, sector = struct.unpack_from("<8sI", table, i * 12)
            self.stages.append((name.split(b"\0")[0].decode("ascii", "replace"), sector))
        self.names = [n for n, _ in self.stages]
        self.exe = None

    def stage_extent(self, idx):
        start = self.stages[idx][1] * SECTOR
        ends = [s * SECTOR for _, s in self.stages if s * SECTOR > start]
        end = min(ends) if ends else self.src.size
        return start, end

    def read_stage(self, idx, expand_dar=True):
        """[StageFile] of stage number idx (DAR archives expanded into their files)."""
        name = self.stages[idx][0]
        start, end = self.stage_extent(idx)
        block = self.src.read(start, end - start)
        if len(block) < 8:
            self.warn("%s: empty stage block" % name)
            return []
        hdr_sectors = block[0] or 1
        tags, p = [], 4
        while p + 8 <= hdr_sectors * SECTOR:
            fid, region, ext, size = struct.unpack_from("<HBBI", block, p)
            if region == 0:
                break
            tags.append((fid, region, ext, size))
            p += 8
        files = []
        pos = hdr_sectors * SECTOR
        i = 0
        n_dar = {"nocache": 0, "resident": 0, "cache": 0, "sound": 0}
        while i < len(tags):
            fid, region, ext, size = tags[i]
            rname = REGIONS.get(region)
            if rname is None:
                self.warn("%s: unknown region %r in stage header, rest of stage skipped"
                          % (name, chr(region)))
                break
            if rname == "cache":
                run = []
                while i < len(tags) and tags[i][1] == region and tags[i][2] != 0xFF:
                    run.append(tags[i])
                    i += 1
                if i >= len(tags) or tags[i][2] != 0xFF:
                    self.warn("%s: cache run without closing tag, rest of stage skipped" % name)
                    break
                total = tags[i][3]
                i += 1
                offs = [t[3] for t in run] + [total]
                for k, (cfid, _, cext, off) in enumerate(run):
                    data = block[pos + off:pos + offs[k + 1]]
                    files.append(StageFile(name, cfid, chr(cext), rname, "cache", data))
                pos += (total + SECTOR - 1) // SECTOR * SECTOR
                continue
            data = block[pos:pos + size]
            if len(data) < size:
                self.warn("%s: file %04x.%s runs past the end of the stage" % (name, fid, chr(ext)))
            if chr(ext) == "d" and expand_dar:
                cname = "%s_dar%d" % (rname, n_dar[rname])
                n_dar[rname] += 1
                files.extend(read_dar(data, name, rname, cname, self.warn))
            else:
                files.append(StageFile(name, fid, chr(ext), rname, rname, data))
            pos += (size + SECTOR - 1) // SECTOR * SECTOR
            i += 1
        return files

    def __iter__(self):
        for i in range(len(self.stages)):
            yield self.stages[i][0], self.read_stage(i)


def find_on_disc(disc, filename, first=("MGS", "")):
    """(name, lba, size, is_dir) of a file on the disc: looked for in the folders of `first`
    (the game reads its data from cdrom:\\MGS\\), then in every folder."""
    seen = set()
    queue = list(first)
    while queue:
        folder = queue.pop(0)
        if folder.upper() in seen:
            continue
        seen.add(folder.upper())
        try:
            entries = disc.listdir(folder)
        except FileNotFoundError:
            continue
        for e in entries:
            if not e[3] and e[0].upper() == filename.upper():
                return e
        queue += [folder + "/" + e[0] if folder else e[0] for e in entries if e[3]]
    return None


EXE_NAME = re.compile(r"S[A-Z]{3}_\d{3}\.\d{2}$", re.I)


def _boot_name(cnf):
    m = re.search(rb"BOOT\s*=\s*cdrom:\\?([^;\s]+)", cnf, re.I)
    return m.group(1).decode("ascii", "replace").replace("\\", "/") if m else None


def exe_from_disc(disc):
    """Bytes of the game's executable (named by SYSTEM.CNF), or None."""
    cnf = find_on_disc(disc, "SYSTEM.CNF", first=("",))
    names = []
    if cnf:
        b = _boot_name(disc.read(cnf[1], cnf[2]))
        if b:
            names.append(b.split("/")[-1])
    for n in names:
        e = find_on_disc(disc, n, first=("",))
        if e:
            return disc.read(e[1], e[2])
    for e in disc.listdir(""):
        if not e[3] and EXE_NAME.match(e[0]):
            return disc.read(e[1], e[2])
    return None


def exe_near(path):
    """Bytes of the game's executable from the folder of an extracted STAGE.DIR (or a
    parent folder), or None."""
    d = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    for _ in range(3):
        try:
            files = os.listdir(d)
        except OSError:
            return None
        want = None
        for f in files:
            if f.upper() == "SYSTEM.CNF":
                with open(os.path.join(d, f), "rb") as fh:
                    want = _boot_name(fh.read())
        for f in files:
            if (want and f.upper() == want.split("/")[-1].upper()) or (not want and EXE_NAME.match(f)):
                with open(os.path.join(d, f), "rb") as fh:
                    return fh.read()
        d = os.path.dirname(d)
    return None


def open_stagedir(path, warn=print):
    """STAGE.DIR from a path: the file itself, a folder containing it, or a disc image
    (.cue/.bin/.iso/.bin.ecm). Returns (StageDir, cleanup callable)."""
    if os.path.isdir(path):
        for n in os.listdir(path):
            if n.upper() == "STAGE.DIR":
                return open_stagedir(os.path.join(path, n), warn)
        raise FileNotFoundError("%s: no STAGE.DIR in this folder" % path)
    low = path.lower()
    if low.endswith(".dir"):
        src = Source(path)
        sd = StageDir(src, warn)
        sd.exe = exe_near(path)
        return sd, src.close
    tmp = None
    import discimage
    if low.endswith(".ecm"):
        import ecm
        import tempfile
        fd, tmp = tempfile.mkstemp(suffix=".bin", dir=os.path.dirname(os.path.abspath(path)))
        os.close(fd)
        warn("decoding %s to a temporary .bin ..." % path)
        ecm.decode(path, tmp)
        img_path = tmp
    else:
        img_path = path
    disc = discimage.DiscImage(img_path)
    entry = find_on_disc(disc, "STAGE.DIR")
    if not entry:
        disc.close()
        raise FileNotFoundError("%s: no STAGE.DIR on this disc" % path)
    _, lba, size, _ = entry
    src = Source(disc=disc, lba=lba, size=size, label="%s:STAGE.DIR" % os.path.basename(path))
    sd = StageDir(src, warn)
    try:
        sd.exe = exe_from_disc(disc)
    except (OSError, ValueError):
        sd.exe = None

    def cleanup():
        disc.close()
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
    return sd, cleanup
