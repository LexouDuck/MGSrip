#!/usr/bin/env python3
"""Dev tool: build a small synthetic STAGE.DIR (made-up models and textures in the game's
formats) to test mgsrip without the game.

    python tools/make_test_stagedir.py test/STAGE.DIR

Stages:
  init  resident .dar: texture "tst_skin" (4 bpp)
  s01a  nocache .dar: rigged "tst_man" (3 joints + 1 extra mesh, welded vertices),
        8 bpp texture "tst_cloth" with transparent pixels;
        cache run: static map piece "01a_r1" (semi-transparent, double-sided part),
        and a .zmd pack of two cubes "tst_cube1"/"tst_cube2"
"""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from names import strcode  # noqa: E402

SECTOR = 2048


def rle(row):
    out, i = bytearray(), 0
    while i < len(row):
        b, n = row[i], 1
        while i + n < len(row) and row[i + n] == b and n < 63:
            n += 1
        if n > 1 or b >= 0xC0:
            out += bytes([0xC0 | n, b])
        else:
            out.append(b)
        i += n
    return bytes(out)


def make_pcx(idx, pal_rgb, bpp, flag_extra=0, vram=(320, 0), clut=(0, 480)):
    h, w = idx.shape
    flag = (1 if bpp == 8 else 0) | flag_extra
    if bpp == 8:
        bpl = w + (w & 1)
        planes = 1
    else:
        bpl = ((w + 7) // 8 + 1) // 2 * 2
        planes = 4
    hdr = bytearray(128)
    hdr[0], hdr[1], hdr[2], hdr[3] = 0x0A, 5, 1, 8 if bpp == 8 else 1
    struct.pack_into("<4H", hdr, 4, 0, 0, w - 1, h - 1)
    struct.pack_into("<2H", hdr, 12, 72, 72)
    if bpp == 4:
        hdr[16:64] = bytes(np.asarray(pal_rgb, np.uint8)[:16].reshape(-1))
    hdr[65] = planes
    struct.pack_into("<HH", hdr, 66, bpl, 1)
    struct.pack_into("<7H", hdr, 0x4A, 12345, flag, vram[0], vram[1], clut[0], clut[1],
                     256 if bpp == 8 else 16)
    body = bytearray()
    for y in range(h):
        if bpp == 8:
            row = bytes(idx[y]) + bytes(bpl - w)
            body += rle(row)
        else:
            line = bytearray()
            for p in range(4):
                bits = ((idx[y] >> p) & 1).astype(np.uint8)
                bits = np.concatenate([bits, np.zeros(bpl * 8 - w, np.uint8)])
                line += np.packbits(bits).tobytes()
            body += rle(bytes(line))
    out = bytes(hdr) + bytes(body)
    if bpp == 8:
        pal = np.zeros((256, 3), np.uint8)
        pal[:len(pal_rgb)] = pal_rgb
        out += b"\x0C" + pal.tobytes()
    return out


# ----------------------------------------------------------------------------- models

def box(cx, cy, cz, sx, sy, sz):
    """8 corners + 6 quads going round each face (clockwise seen from outside, y down)."""
    v = []
    for z in (-1, 1):
        for y in (-1, 1):
            for x in (-1, 1):
                v.append((cx + x * sx, cy + y * sy, cz + z * sz))
    # indices: x + 2y + 4z
    quads = [(0, 1, 3, 2), (5, 4, 6, 7), (4, 0, 2, 6), (1, 5, 7, 3), (4, 5, 1, 0), (2, 3, 7, 6)]
    return v, quads


def orient(v, quads):
    """Make each quad go clockwise on screen when seen from outside, i.e. (with y down and
    the PS1's clockwise = front rule) its geometric normal (b-a)x(c-a) points outward... we
    just pick the order whose normal points away from the box centre in game space with the
    convention n = (v1-v0)x(v3-v0) pointing outward."""
    v = np.array(v, float)
    c = v.mean(axis=0)
    out = []
    for q in quads:
        a, b, d = v[q[0]], v[q[1]], v[q[3]]
        n = np.cross(b - a, d - a)
        fc = v[list(q)].mean(axis=0)
        out.append(q if np.dot(n, fc - c) < 0 else q[::-1])
    return out


def face_normals(v, quads):
    v = np.array(v, float)
    c = v.mean(axis=0)
    ns = []
    for q in quads:
        fc = v[list(q)].mean(axis=0)
        d = fc - c
        ax = np.argmax(np.abs(d))
        n = np.zeros(3)
        n[ax] = np.sign(d[ax])
        ns.append(n)
    return ns


def build_kmd(parts, n_joints):
    """parts: dicts(flag, t, parent, extend, verts [(x,y,z,link)], faces [(i0..i3)],
    norms [(x,y,z)], nfaces [(n0..n3)], uvs [[(u,v)*4]], tex [id])"""
    head = struct.pack("<2i6i", n_joints, len(parts), -500, -2000, -500, 500, 0, 500)
    table = bytearray()
    data = bytearray()
    base = 32 + 88 * len(parts)

    def put(b):
        while len(data) % 4:
            data.append(0)
        off = base + len(data)
        data.extend(b)
        return off

    for p in parts:
        vb = b"".join(struct.pack("<4h", *[int(x) for x in vv]) for vv in p["verts"])
        ib = bytes(i for f in p["faces"] for i in f)
        nb = b"".join(struct.pack("<4h", *[int(round(x * 4096)) for x in n], 0) for n in p["norms"])
        nib = bytes(i for f in p["nfaces"] for i in f)
        ub = bytes(c for f in p["uvs"] for uv in f for c in uv)
        tb = struct.pack("<%dH" % len(p["tex"]), *p["tex"])
        ov, oi, on, oni, ou, ot = put(vb), put(ib), put(nb), put(nib), put(ub), put(tb)
        vv = np.array([x[:3] for x in p["verts"]])
        lo, hi = vv.min(axis=0).astype(int), vv.max(axis=0).astype(int)
        table += struct.pack("<Ii6i3iiiiIIiIIIII", p["flag"], len(p["faces"]), *lo, *hi, *p["t"],
                             p["parent"], p["extend"], len(p["verts"]), ov, oi, len(p["norms"]), on, oni,
                             ou, ot, 0)
    return head + bytes(table) + bytes(data)


def box_part(center, size, tex, t, parent=-1, extend=-1, flag=0x1, link_top_to=None):
    v, q = box(*center, *size)
    q = orient(v, q)
    ns = face_normals(v, q)
    verts = [(x, y, z, -1) for x, y, z in v]
    if link_top_to:                      # weld the top 4 corners (y = -1) to parent vertices
        for k, pv in link_top_to.items():
            x, y, z, _ = verts[k]
            verts[k] = (x, y, z, pv)
    uvs = [[(0, 0), (255, 0), (255, 255), (0, 255)] for _ in q]
    return dict(flag=flag, t=t, parent=parent, extend=extend, verts=verts, faces=q, norms=ns,
                nfaces=[(i, i, i, i) for i in range(len(q))], uvs=uvs, tex=[tex] * len(q))


def tst_man():
    skin, cloth = strcode("tst_skin"), strcode("tst_cloth")
    # torso: joint 0 at origin; body from y=-1400 (top) to y=-800 (hips)... game y is down
    torso = box_part((0, -1100, 0), (220, 300, 120), cloth, (0, -1000, 0 + 0) if False else (0, 0, 0))
    torso["verts"] = [(x, y, z, -1) for x, y, z, _ in torso["verts"]]
    # head: joint 1, child of torso, positioned at the neck (y = -1400)
    head = box_part((0, -150, 0), (100, 150, 100), skin, (0, -1400, 0), parent=0)
    # arm: joint 2, child of torso at the right shoulder; its top corners welded to torso
    # corners 1 (x+, y-, z-) and 5 (x+, y-, z+)
    arm = box_part((60, 300, 0), (60, 300, 60), skin, (220, -1400, 0), parent=0,
                   link_top_to={0: 1, 4: 5})
    # extra mesh drawn with the head (a hat), index 3
    hat = box_part((0, -330, 0), (130, 30, 130), cloth, (0, 0, 0), parent=1)
    head["extend"] = 3
    return build_kmd([torso, head, arm, hat], 3)


def map_piece():
    floor_tex = strcode("tst_floor")
    v = [(-2000, 0, -2000), (2000, 0, -2000), (2000, 0, 2000), (-2000, 0, 2000)]
    floor = dict(flag=0x1, t=(0, 0, 0), parent=-1, extend=-1, verts=[(*x, -1) for x in v],
                 faces=[(0, 3, 2, 1)], norms=[(0, -1, 0)], nfaces=[(0, 0, 0, 0)],
                 uvs=[[(0, 0), (0, 255), (255, 255), (255, 0)]], tex=[floor_tex])
    glass = box_part((0, -500, 0), (400, 500, 20), strcode("tst_glass"), (0, 0, 0), flag=0x1 | 0x2 | 0x400)
    return build_kmd([floor, glass], 2)


def cube_kmd_def(size, tex):
    p = box_part((0, -size, 0), (size, size, size), tex, (0, 0, 0))
    return p


def zmd(models):
    """models: [(id, [part dicts], n_joints)]"""
    packs, data = bytearray(), bytearray()
    for kid, parts, nj in models:
        packs += struct.pack("<I2i6i", kid, nj, len(parts), 0, 0, 0, 0, 0, 0)
        for p in parts:
            def put(b):
                while len(data) % 4:
                    data.append(0)
                off = len(data)
                data.extend(b)
                return off
            vb = b"".join(struct.pack("<4h", *[int(x) for x in vv]) for vv in p["verts"])
            ov = put(vb)
            oi = put(bytes(i for f in p["faces"] for i in f))
            on = put(b"".join(struct.pack("<4h", *[int(round(x * 4096)) for x in n], 0) for n in p["norms"]))
            oni = put(bytes(i for f in p["nfaces"] for i in f))
            ou = put(bytes(c for f in p["uvs"] for uv in f for c in uv))
            ot = put(struct.pack("<%dH" % len(p["tex"]), *p["tex"]))
            packs += struct.pack("<Ii6i3iiiiIIiIIIII", p["flag"], len(p["faces"]), 0, 0, 0, 0, 0, 0, *p["t"],
                                 p["parent"], p["extend"], len(p["verts"]), ov, oi, len(p["norms"]), on, oni,
                                 ou, ot, 0)
    hdr = struct.pack("<4I", 0x444d5a, len(models), len(packs), len(data))
    return hdr + bytes(packs) + bytes(data)


# ----------------------------------------------------------------------------- textures

def textures():
    out = {}
    # tst_skin: 4 bpp 32x32 gradient stripes
    idx = np.fromfunction(lambda y, x: ((x // 2 + y // 4) % 15) + 1, (32, 32), dtype=int).astype(np.uint8)
    pal = [(0, 0, 0)] + [(200 - i * 8, 150 + i * 4, 120 + i * 6) for i in range(15)]
    out["tst_skin"] = make_pcx(idx, pal, 4)
    # tst_cloth: 8 bpp 64x32 checker with a transparent hole
    idx = np.fromfunction(lambda y, x: ((x // 8 + y // 8) % 2) * 100 + (x % 50) + 1, (32, 64),
                          dtype=int).astype(np.uint8)
    idx[12:20, 28:36] = 0
    pal = [(0, 0, 0)] + [(40 + (i % 50) * 3, 60, min(255, 90 + (i // 100) * 80)) for i in range(1, 256)]
    out["tst_cloth"] = make_pcx(idx, pal, 8)
    # tst_floor: 4 bpp 16x16 tiles
    idx = np.fromfunction(lambda y, x: 1 + ((x // 4 + y // 4) % 2) * 2, (16, 16), dtype=int).astype(np.uint8)
    pal = [(0, 0, 0), (90, 90, 90), (8, 8, 8), (160, 160, 150)] + [(0, 0, 0)] * 12
    out["tst_floor"] = make_pcx(idx, pal, 4)
    # tst_glass: 4 bpp, blend mode "add" (flag bits 4-5 = 1)
    idx = np.full((8, 8), 1, np.uint8)
    pal = [(0, 0, 0), (100, 180, 255)] + [(0, 0, 0)] * 14
    out["tst_glass"] = make_pcx(idx, pal, 4, flag_extra=0x10)
    return out


def dar(files):
    out = bytearray()
    for fid, ext, data in files:
        while len(data) % 4:
            data += b"\0"
        out += struct.pack("<HHI", fid, ord(ext), len(data)) + data
    return bytes(out)


def stage_block(entries):
    """entries: ('n'|'r', id, ext, data) single files, or ('c', [(id, ext, data)]) cache run."""
    tags, body = bytearray(), bytearray()
    for e in entries:
        if e[0] == "c":
            run = bytearray()
            for fid, ext, data in e[1]:
                tags += struct.pack("<HBBI", fid, ord("c"), ord(ext), len(run))
                run += data
                while len(run) % 4:
                    run.append(0)
            tags += struct.pack("<HBBI", 0, ord("c"), 0xFF, len(run))
            body += run
        else:
            region, fid, ext, data = e
            tags += struct.pack("<HBBI", fid, ord(region), ord(ext), len(data))
            body += data
        body += bytes(-len(body) % SECTOR)
    hdr = bytearray(SECTOR)
    nsec = 1 + len(body) // SECTOR
    hdr[0:4] = struct.pack("<BBH", 1, 0, nsec)
    hdr[4:4 + len(tags)] = tags
    return bytes(hdr) + bytes(body)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "test/STAGE.DIR"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tx = textures()
    sc = strcode
    init = stage_block([("r", 0, "d", dar([(sc("tst_skin"), "p", tx["tst_skin"])]))])
    s01a = stage_block([
        ("n", 0, "d", dar([(sc("tst_cloth"), "p", tx["tst_cloth"]), (sc("tst_man"), "k", tst_man())])),
        ("c", [(sc("01a_r1"), "k", map_piece()), (sc("tst_floor"), "p", tx["tst_floor"]),
               (sc("tst_glass"), "p", tx["tst_glass"])]),
        ("n", 0, "d", dar([(sc("tst_cubes"), "z",
                            zmd([(sc("tst_cube1"), [cube_kmd_def(200, sc("tst_floor"))], 1),
                                 (sc("tst_cube2"), [cube_kmd_def(400, sc("tst_skin"))], 1)]))])),
    ])
    stages = [("init", init), ("s01a", s01a)]
    table = bytearray()
    blob = bytearray()
    first = 1
    sec = first
    for name, blk in stages:
        table += struct.pack("<8sI", name.encode(), sec)
        blob += blk
        sec += len(blk) // SECTOR
    head = struct.pack("<I", len(table)) + table
    head += bytes(SECTOR - len(head))
    with open(out, "wb") as f:
        f.write(head + blob)
    print("wrote", out)


if __name__ == "__main__":
    main()
