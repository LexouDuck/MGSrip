#!/usr/bin/env python3
"""
mgsrip — batch model ripper for Metal Gear Solid (PlayStation).

Rips every 3D model (.kmd, and the models packed in .zmd files) from the game's STAGE.DIR
into one folder per model, each with .gltf/.bin, .dae and .obj/.mtl files and the model's
textures as .png files beside them. See README.md.

    python mgsrip.py "Metal Gear Solid (Disc 1).cue" -o mgs_models
    python mgsrip.py STAGE.DIR -o mgs_models --only "sne_*,mgrex*"
    python mgsrip.py disc1.cue disc2.cue -o mgs_models          # both discs, duplicates merged
    python mgsrip.py STAGE.DIR --list                            # what's in it
    python mgsrip.py STAGE.DIR --dump raw_files                  # raw files, by stage
"""
import argparse
import fnmatch
import hashlib
import os
import re
import sys
import time

import numpy as np
from collections import Counter, OrderedDict, defaultdict

import discimage
import export
import kmd
import areas as areasmod
import labels
import motion_names
import oar as oarmod
import names as namesmod
import pcx
import stagedir
from stagedir import StageFile, ext_name

VERSION = "0.1"
MODEL_EXTS = ("k", "z")
SAFE = re.compile(r"[^A-Za-z0-9_.\-]")
FOLDER_SAFE = re.compile(r"[^A-Za-z0-9_.\- ]")


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- inputs

def loose_files(root, warn):
    """Already-extracted files: <root>/<stage>/<name>.<ext> (any depth; the folder holding a
    file is its stage). Names may be the 4-digit hex hash (as written by --dump, Rex, etc.)
    or the real name. .dar archives are expanded."""
    out = []
    for dirpath, _, files in os.walk(root):
        stage = os.path.basename(dirpath) if os.path.abspath(dirpath) != os.path.abspath(root) \
            else os.path.basename(os.path.abspath(root))
        for f in sorted(files):
            stem, ext = os.path.splitext(f)
            ext = ext[1:].lower()
            if not ext or ext in ("tsv", "txt", "md", "png", "json"):
                continue
            path = os.path.join(dirpath, f)
            with open(path, "rb") as fh:
                data = fh.read()
            if re.fullmatch(r"[0-9a-fA-F]{4}", stem):
                fid = int(stem, 16)
            else:
                fid = namesmod.strcode(stem)
            if ext == "dar":
                out.extend(stagedir.read_dar(data, stage, "loose", f, warn))
            elif ext.upper() == "DIR":
                continue
            else:
                out.append(StageFile(stage, fid, ext[0], "loose", f, data))
    return out


def load_inputs(paths, warn):
    """([(source label, stage name, [StageFile])] in disc order, the game's executable
    (bytes) if one was found)."""
    stages = []
    exe = None
    seen = {}
    for path in paths:
        # the same disc given twice (e.g. "disc_1.*" matching both the .cue and the .bin)
        real = path
        if path.lower().endswith(".cue"):
            try:
                real = discimage.bin_from_cue(path)
            except (OSError, ValueError):
                pass
        real = os.path.normcase(os.path.realpath(real))
        if real in seen:
            log("%s: same disc as %s, skipped" % (path, seen[real]))
            continue
        seen[real] = path
        if os.path.isdir(path) and not any(n.upper() == "STAGE.DIR" for n in os.listdir(path)):
            files = loose_files(path, warn)
            by_stage = OrderedDict()
            for f in files:
                by_stage.setdefault(f.stage, []).append(f)
            for s, fl in by_stage.items():
                stages.append((path, s, fl))
            log("%s: %d loose files in %d folders" % (path, len(files), len(by_stage)))
            continue
        try:
            sd, cleanup = stagedir.open_stagedir(path, warn)
        except (OSError, ValueError) as e:
            if len(paths) == 1:
                raise SystemExit("error: %s" % e)
            warn("%s skipped: %s" % (path, e))
            continue
        try:
            log("%s: %d stages" % (sd.src.label, len(sd.stages)))
            if exe is None and getattr(sd, "exe", None):
                exe = sd.exe
            for i, (name, _) in enumerate(sd.stages):
                stages.append((sd.src.label, name, sd.read_stage(i)))
        finally:
            cleanup()
    return stages, exe


# ----------------------------------------------------------------------------- textures

class TextureIndex:
    """Finds the texture a model's face uses. The game looks textures up by id in VRAM,
    where the current stage's textures sit beside the resident ones loaded earlier, so: the
    model's own stage first, then any 'init' / resident copy, then the most common copy
    anywhere."""

    def __init__(self, stages, names, warn):
        self.names, self.warn = names, warn
        self.by_stage = defaultdict(dict)
        self.glob = defaultdict(list)
        self._decoded = {}
        for _, sname, files in stages:
            for f in files:
                if f.ext != "p":
                    continue
                self.by_stage[sname].setdefault(f.id, f)
                self.glob[f.id].append(f)

    def decode(self, f):
        h = hashlib.sha1(f.data).hexdigest()
        if h not in self._decoded:
            try:
                self._decoded[h] = (h, pcx.decode(f.data))
            except Exception as e:  # noqa: BLE001
                self.warn("%s/%s: bad texture (%s)" % (f.stage, f.default_name(), e))
                self._decoded[h] = (h, None)
        return self._decoded[h]

    def find(self, tid, stage):
        f = self.by_stage.get(stage, {}).get(tid)
        if f is None:
            cands = self.glob.get(tid)
            if not cands:
                return None
            pref = [c for c in cands if c.stage == "init" or c.region == "resident"]
            if pref:
                f = pref[0]
            else:
                cnt = Counter(hashlib.sha1(c.data).digest() for c in cands)
                best = cnt.most_common(1)[0][0]
                f = next(c for c in cands if hashlib.sha1(c.data).digest() == best)
        h, tex = self.decode(f)
        if tex is None:
            return None
        name = self.names.lookup(tid, "p", f.stage) or ("tex_%04x" % tid)
        return dict(file=f, hash=h, tex=tex, name=SAFE.sub("_", name))


# ----------------------------------------------------------------------------- motions

class Archive:
    def __init__(self, name, oar, stages, digest):
        self.name, self.oar, self.stages, self.digest = name, oar, stages, digest


class MotionIndex:
    """The motion archives (.oar) of all stages, identical copies merged."""

    def __init__(self, stages, names, curves, warn):
        self.curves, self.warn = curves, warn
        by_hash = OrderedDict()
        for _, sname, files in stages:
            for f in files:
                if f.ext != "o":
                    continue
                h = hashlib.sha1(f.data).hexdigest()
                if h in by_hash:
                    if sname not in by_hash[h].stages:
                        by_hash[h].stages.append(sname)
                    continue
                try:
                    o = oarmod.Oar(f.data)
                except oarmod.OarError as e:
                    warn("%s/%s: can't read motion archive (%s)" % (sname, f.default_name(), e))
                    continue
                nm = names.lookup(f.id, "o", sname) or ("%04x" % f.id)
                by_hash[h] = Archive(SAFE.sub("_", nm), o, [sname], h)
        self.archives = list(by_hash.values())
        self._decoded = {}

    def for_model(self, e, mode):
        """Archives for a model entry: same number of joints, and (matched) named after the
        model or its character / (all) from one of its stages."""
        nj = e.model.n_joints
        cands = [x for x in self.archives if x.oar.n_joint == nj]
        if mode == "all":
            return [x for x in cands if set(x.stages) & set(e.stages)]
        _, lab = labels.label(e.name)
        return [x for x in cands if x.name == e.name or (lab and labels.motion_label(x.name) == lab)]

    def motions(self, archives):
        """[(animation name, oar.Motion)] of some archives, identical motions given once."""
        out, seen = [], set()
        for x in archives:
            for i in range(x.oar.n_motion):
                key = (x.digest, i)
                if key not in self._decoded:
                    try:
                        self._decoded[key] = oarmod.decode(x.oar, i, self.curves)
                    except oarmod.OarError as err:
                        self.warn("%s.oar: motion %d: %s" % (x.name, i, err))
                        self._decoded[key] = None
                m = self._decoded[key]
                if m is None:
                    continue
                sig = hashlib.sha1(m.rots.tobytes() + m.root.tobytes()).digest()
                if sig in seen:
                    continue
                seen.add(sig)
                out.append((motion_names.motion_name(x.name, i), m))
        return out


# ----------------------------------------------------------------------------- models

class Entry:
    def __init__(self, name, model, stage, src_file, sub=None):
        self.name, self.model, self.stage, self.src_file, self.sub = name, model, stage, src_file, sub
        self.stages = [stage]
        self.textures = {}
        self.sig = None


def collect_models(stages, names, warn):
    out = []
    for _, sname, files in stages:
        for f in files:
            if f.ext == "k":
                try:
                    m = kmd.parse_kmd(f.data)
                except Exception as e:  # noqa: BLE001
                    warn("%s/%s: can't read model (%s)" % (sname, f.default_name(), e))
                    continue
                nm = names.lookup(f.id, "k", sname) or ("%04x" % f.id)
                out.append(Entry(nm, m, sname, f))
            elif f.ext == "z":
                try:
                    subs = kmd.parse_zmd(f.data)
                except Exception as e:  # noqa: BLE001
                    warn("%s/%s: can't read model pack (%s)" % (sname, f.default_name(), e))
                    continue
                zname = names.lookup(f.id, "z", sname) or ("%04x" % f.id)
                for k, (kid, m) in enumerate(subs):
                    nm = names.lookup(kid, "k", sname) or ("%s_%04x" % (zname, kid))
                    out.append(Entry(nm, m, sname, f, sub=(k, kid)))
    return out


def model_bytes(e):
    if e.sub is None:
        return e.src_file.data
    return e.src_file.data + struct_pack_i(e.sub[0])


def struct_pack_i(i):
    return i.to_bytes(4, "little")


def matches(patterns, *values):
    return any(fnmatch.fnmatch(v.lower(), p.lower()) for p in patterns for v in values if v)


# ----------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description="Rip the 3D models of Metal Gear Solid (PS1).")
    ap.add_argument("inputs", nargs="+", help="disc image (.cue/.bin/.iso/.bin.ecm), STAGE.DIR, or a "
                    "folder (holding STAGE.DIR, or extracted stage files)")
    ap.add_argument("-o", "--out", default="mgs_models", help="output folder (default: mgs_models)")
    ap.add_argument("--names", help="JoyDict clone (https://github.com/Joy-Division/JoyDict) for real "
                    "file names; looked for next to mgsrip.py by default")
    ap.add_argument("--extra-names", metavar="FILE", help="text file of more file names (one per line, "
                    "e.g. snake.kmd) to recognise")
    ap.add_argument("--only", help="comma-separated model names / glob patterns / stage names to rip")
    ap.add_argument("--stages", help="comma-separated stage names (or globs) to read")
    ap.add_argument("--layout", choices=["category", "stage", "flat"], default="category",
                    help="output folders: category (default: <category>/<label>/<model>, e.g. "
                    "characters/Solid Snake/sne_nude, maps/02a/02a_r1), stage (<stage>/<model>) or flat (<model>)")
    ap.add_argument("--flat", action="store_true", help="same as --layout flat")
    ap.add_argument("--scale", type=float, default=0.001, help="metres per game unit (default 0.001: the "
                    "game works in millimetres)")
    ap.add_argument("--preview", action="store_true", help="also write preview.glb (textures embedded) in "
                    "each folder, for online previews")
    ap.add_argument("--keep-duplicates", action="store_true", help="write a model again for every stage "
                    "it appears in (default: identical models are written once)")
    ap.add_argument("--lit", action="store_true", help="lit materials (default: unlit, showing the "
                    "textures as they are)")
    ap.add_argument("--anims", choices=["matched", "all", "none"], default="matched",
                    help="motions to give rigged models: matched (default: the motion archives named "
                    "after the model or its character, e.g. sne_07a for sne_nude), all (every archive "
                    "for the same skeleton in the model's stages), none")
    ap.add_argument("--no-root-motion", action="store_true", help="don't move the root joint (walks "
                    "stay in place, the body keeps its rest height)")
    ap.add_argument("--dae-anims", action="store_true", help="put the animations in the .dae too (one "
                    "timeline, one clip per motion; can make very large files)")
    ap.add_argument("--exe", help="the game's executable (e.g. SLUS_005.94), for its animation easing "
                    "curves; found on the disc / next to STAGE.DIR by default")
    ap.add_argument("--normals", choices=["auto", "keep", "flip"], default="auto",
                    help="stored normals: auto (turn them round if most point away from their faces), "
                    "keep, flip")
    for fmt in ("gltf", "dae", "obj"):
        ap.add_argument("--no-" + fmt, action="store_true", help="don't write ." + fmt)
    ap.add_argument("--list", action="store_true", help="list stages and their files, write nothing")
    ap.add_argument("--dump", metavar="DIR", help="write the raw files of every stage to DIR/<stage>/ "
                    "and stop")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)

    warnings = []

    def warn(msg):
        warnings.append(msg)
        if not a.quiet:
            log("  warning: " + msg)

    jd = namesmod.find_joydict(a.names)
    names = namesmod.Names(jd)
    if a.extra_names:
        names.add_list(a.extra_names)
    if jd:
        log("names: %s (%d known)" % (jd, len(names.glob)))
    else:
        log("names: JoyDict not found, files are named by hash (see README: --names)")

    t0 = time.time()
    stages, exe = load_inputs(a.inputs, warn)
    if not stages:
        raise SystemExit("error: nothing to read in %s" % ", ".join(a.inputs))
    if a.stages:
        pats = [p.strip() for p in a.stages.split(",") if p.strip()]
        stages = [s for s in stages if matches(pats, s[1])]

    if a.list or a.dump:
        for label, sname, files in stages:
            cnt = Counter(ext_name(f.ext) for f in files)
            log("%-10s %5d files  %s" % (sname, len(files), "  ".join("%s:%d" % kv for kv in sorted(cnt.items()))))
            if a.dump:
                d = os.path.join(a.dump, SAFE.sub("_", sname))
                os.makedirs(d, exist_ok=True)
                seen = Counter()
                for f in files:
                    nm = names.lookup(f.id, f.ext, sname)
                    base = SAFE.sub("_", nm) if nm else "%04x" % f.id
                    fn = "%s.%s" % (base, ext_name(f.ext))
                    seen[fn] += 1
                    if seen[fn] > 1:
                        fn = "%s~%d.%s" % (base, seen[fn], ext_name(f.ext))
                    with open(os.path.join(d, fn), "wb") as fh:
                        fh.write(f.data)
        if a.dump:
            log("raw files written to %s" % a.dump)
        return 0

    if a.exe:
        with open(a.exe, "rb") as fh:
            exe = fh.read()
    curves = oarmod.read_curves(exe) if exe else None
    if a.anims != "none":
        if curves is None:
            warn("animation easing curves not found (%s): in-betweens are straight lines, keys are exact"
                 % ("not in the executable" if exe else "no game executable found, see --exe"))
    motions = MotionIndex(stages, names, curves, warn)
    if a.anims != "none":
        log("%d motion archives" % len(motions.archives))

    areas = areasmod.Areas(stages)
    if areas.by_stage:
        log("%d area names found in the stage scripts" % len(areas.by_stage))
    texidx = TextureIndex(stages, names, warn)
    entries = collect_models(stages, names, warn)
    log("%d models found (%.1fs)" % (len(entries), time.time() - t0))
    if a.only:
        pats = [p.strip() for p in a.only.split(",") if p.strip()]
        entries = [e for e in entries if matches(pats, e.name, e.stage, "%04x" % e.src_file.id)]

    # resolve textures + dedupe
    unique = OrderedDict()
    for e in entries:
        sig = hashlib.sha1(model_bytes(e))
        for tid in e.model.texture_ids():
            t = texidx.find(tid, e.stage)
            e.textures[tid] = t
            sig.update(b"%04x:%s;" % (tid, (t["hash"] if t else "none").encode()))
        e.sig = sig.hexdigest()
        key = (e.sig, e.stage) if a.keep_duplicates else e.sig
        if key in unique:
            if e.stage not in unique[key].stages:
                unique[key].stages.append(e.stage)
        else:
            unique[key] = e
    log("%d distinct models to write" % len(unique))

    # folder names
    used = {}
    rows = []
    os.makedirs(a.out, exist_ok=True)
    n_ok = 0
    for e in unique.values():
        base = SAFE.sub("_", e.name)
        name = base
        if name in used:
            name = "%s_%s" % (base, e.stage)
            k = 2
            while name in used:
                name = "%s_%s_%d" % (base, e.stage, k)
                k += 1
        used[name] = e
        category, lab = labels.label(e.name)
        if category == "maps" and re.fullmatch(r"\d\d[a-z]", lab) and areas.map(lab):
            lab = "%s %s" % (lab, areas.map(lab))
        layout = "flat" if a.flat else a.layout
        if layout == "flat":
            folder = os.path.join(a.out, name)
        elif layout == "stage":
            sfolder = e.stage + (" " + areas.stage(e.stage) if areas.stage(e.stage) else "")
            folder = os.path.join(a.out, FOLDER_SAFE.sub("_", sfolder).strip(), name)
        else:
            folder = os.path.join(a.out, *[p for p in (category, FOLDER_SAFE.sub("_", lab).strip()) if p], name)
        try:
            tex_map = {}
            tnames = {}
            for tid, t in e.textures.items():
                if t is None:
                    tex_map[tid] = ("tex_%04x" % tid, None)
                    continue
                tn = t["name"]
                # two different textures with the same name in one model
                if tn in tnames and tnames[tn] != t["hash"]:
                    tn = "%s_%04x" % (tn, tid)
                tnames[tn] = t["hash"]
                tex_map[tid] = (tn, t["tex"])
            flip = {"auto": None, "keep": False, "flip": True}[a.normals]
            mesh = export.build_mesh(e.model, name, tex_map, a.scale, flip, a.lit)
            arcs = []
            if mesh.rigged and a.anims != "none":
                arcs = motions.for_model(e, a.anims)
                # "_default": the rest pose, first in name order so importers show it first
                rest = oarmod.Motion(1, np.zeros((1, e.model.n_joints, 3), np.int32), np.zeros((1, 3), np.int32))
                mesh.anims = [("_default", rest)] + motions.motions(arcs)
                mesh.root_motion = not a.no_root_motion
            if mesh.n_tris == 0:
                warn("%s/%s: no polygons, skipped" % (e.stage, e.name))
                continue
            os.makedirs(folder, exist_ok=True)
            export.write_textures(folder, mesh)
            extras = dict(source="Metal Gear Solid (PS1)", file="%s.%s" % (e.name, "kmd" if e.sub is None else "zmd"),
                          stages=e.stages, ripped_by="mgsrip " + VERSION)
            if not a.no_gltf:
                export.write_gltf(folder, mesh, extras)
            if not a.no_dae:
                export.write_dae(folder, mesh, a.dae_anims)
            if not a.no_obj:
                export.write_obj(folder, mesh, "Metal Gear Solid (PS1): %s" % e.name)
            if a.preview:
                export.write_glb(os.path.join(folder, "preview.glb"), mesh, extras)
            n_ok += 1
            missing = mesh.stats["missing_textures"]
            if missing:
                warn("%s/%s: texture(s) not found: %s" % (e.stage, e.name, " ".join("%04x" % m for m in missing)))
            rows.append([name, os.path.relpath(folder, a.out), category, lab, e.name,
                         "%04x" % (e.src_file.id if e.sub is None else e.sub[1]),
                         "zmd:%04x" % e.src_file.id if e.sub else "kmd", ",".join(e.stages),
                         str(e.model.n_joints), str(len(e.model.parts)), "yes" if mesh.rigged else "no",
                         str(e.model.n_faces), str(mesh.n_tris), str(e.model.n_linked), "%.0f" % e.model.weld_gap(),
                         ",".join(sorted({m.tex_file[:-4] for m in mesh.materials if m.tex is not None})),
                         ",".join("%04x" % m for m in missing),
                         "flipped" if mesh.stats["normals_flipped"] else "kept",
                         str(max(0, len(mesh.anims) - 1)), ",".join(x.name for x in arcs)])
            if not a.quiet:
                log("  %-28s %-8s %3d parts %5d tris  %s%s" % (name, e.stage, len(e.model.parts), mesh.n_tris,
                                                              "rigged" if mesh.rigged else "static",
                                                              ", %d animations" % (len(mesh.anims) - 1) if len(mesh.anims) > 1 else ""))
        except Exception as ex:  # noqa: BLE001
            warn("%s/%s: export failed (%s: %s)" % (e.stage, e.name, type(ex).__name__, ex))

    with open(os.path.join(a.out, "manifest.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(["model", "folder", "category", "label", "file_name", "file_id", "container", "stages", "joints", "parts",
                           "rigged", "quads", "triangles", "welded_vertices", "weld_gap", "textures", "missing_textures",
                           "normals", "animations", "motion_archives"]) + "\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    if warnings:
        with open(os.path.join(a.out, "warnings.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(warnings) + "\n")
    log("%d models written to %s in %.1fs (%d warnings%s)" % (
        n_ok, a.out, time.time() - t0, len(warnings), ", see warnings.txt" if warnings else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
