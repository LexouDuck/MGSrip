"""
MGS .pcx textures: ordinary ZSoft PCX files (RLE, 4-bit as 4 bit planes or 8-bit with a
256-colour palette at the end) whose header padding holds the PS1 upload information:

    at 0x42 (after screen_width/height, inside the 54-byte filler):
    u16 stamp (12345), u16 flag, u16 px, py (VRAM position), u16 cx, cy (CLUT position),
    u16 n_colors

flag bit 0: 8 bpp (else 4 bpp); bits 4-5: the PS1 semi-transparency mode used when a
polygon with this texture is drawn semi-transparent (0: 50% back + 50% front, 1: back +
front, 2: back - front, 3: back + 25% front).

The game turns the palette into PS1 colours (5 bits per channel) and uses the low 3 bits of
the 8-bit values as the STP flag: a colour whose r, g and b are all 0 is fully transparent
(PS1 colour 0x0000), every other colour is opaque.
"""
import struct

import numpy as np

STAMP = 12345


class PcxError(ValueError):
    pass


class Texture:
    def __init__(self, rgba, index, palette, flag, vram, clut, n_colors):
        self.rgba = rgba            # (h, w, 4) uint8
        self.index = index          # (h, w) palette indices
        self.palette = palette      # (n, 4) uint8 RGBA (PS1-quantised)
        self.flag = flag
        self.vram, self.clut, self.n_colors = vram, clut, n_colors

    @property
    def bpp(self):
        return 8 if self.flag & 1 else 4

    @property
    def abr(self):
        return (self.flag >> 4) & 3

    @property
    def width(self):
        return self.rgba.shape[1]

    @property
    def height(self):
        return self.rgba.shape[0]

    @property
    def has_transparency(self):
        return bool((self.rgba[:, :, 3] == 0).any())


def _rle(data, pos, count):
    out = bytearray()
    n = len(data)
    while len(out) < count and pos < n:
        c = data[pos]
        pos += 1
        if c > 0xC0:
            if pos >= n:
                break
            out += bytes([data[pos]]) * (c - 0xC0)
            pos += 1
        else:
            out.append(c)
    if len(out) < count:
        out += bytes(count - len(out))
    return bytes(out[:count]), pos


def _ps1_palette(raw, n):
    rgb = np.frombuffer(raw, np.uint8)[:n * 3].reshape(-1, 3).astype(np.int32)
    q = rgb >> 3
    pal = np.zeros((len(rgb), 4), np.uint8)
    pal[:, :3] = (q << 3) | (q >> 2)
    pal[:, 3] = np.where(rgb.any(axis=1), 255, 0)
    return pal


def decode(data):
    if len(data) < 128 or data[0] != 0x0A:
        raise PcxError("not a PCX file")
    enc, bpp_hdr = data[2], data[3]
    x0, y0, x1, y1 = struct.unpack_from("<4H", data, 4)
    n_planes = data[65]
    bpl = struct.unpack_from("<H", data, 66)[0]
    stamp, flag, px, py, cx, cy, ncol = struct.unpack_from("<7H", data, 0x4A)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    if not (0 < w <= 1024 and 0 < h <= 512):
        raise PcxError("bad size %dx%d" % (w, h))
    if stamp != STAMP:
        # not an MGS texture header; guess the depth from the standard header
        flag = 1 if (bpp_hdr == 8 and n_planes == 1) else 0
    body = data[128:]
    if flag & 1:                                    # 8 bpp, 1 plane
        if enc == 1:
            pix, pos = _rle(body, 0, bpl * h)
        else:
            pix, pos = body[:bpl * h], bpl * h
        idx = np.frombuffer(pix, np.uint8).reshape(h, bpl)[:, :w]
        tail = data[128 + pos:]
        if len(tail) >= 769 and tail[0] == 0x0C:
            praw = tail[1:769]
        elif len(data) >= 769 and data[-769] == 0x0C:
            praw = data[-768:]
        else:
            praw = tail[-768:] if len(tail) >= 768 else bytes(768)
        pal = _ps1_palette(praw, 256)
    else:                                           # 4 bpp, 4 planes of 1 bit
        planes = max(1, n_planes)
        line = bpl * planes
        if enc == 1:
            pix, _ = _rle(body, 0, line * h)
        else:
            pix = body[:line * h]
        bits = np.unpackbits(np.frombuffer(pix, np.uint8).reshape(h, planes, bpl), axis=2)[:, :, :w]
        idx = np.zeros((h, w), np.uint8)
        for p in range(min(planes, 4)):
            idx |= bits[:, p, :] << p
        pal = _ps1_palette(data[16:64], 16)
    n = ncol if (stamp == STAMP and 0 < ncol <= len(pal)) else len(pal)
    pal = pal[:max(n, 1)]
    safe = np.minimum(idx, len(pal) - 1)
    rgba = pal[safe]
    return Texture(np.ascontiguousarray(rgba), idx, pal, flag, (px, py), (cx, cy), n)
