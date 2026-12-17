"""
MGS (PS1) .oar motion archives: every motion ("action") of one skeleton.

    u32 (pointer, set at load), u32 n_joint, u32 n_motion, u32 (pointer, set at load)
    u16 table[n_motion][n_joint + 2]   per motion: frame count, then the offset (in u16
                                       words, from the start of the archive data) of the
                                       root stream and of each joint's stream
    u16 archive[]                      the streams

Streams are read as little-endian bit fields, least significant bit first, across u16
words. Values are signed (two's complement in their width); a width of 0 reads 0.

Root stream: s16 base height; 16 bits: widths of x, y, z (4 bits each); then per frame the
movement x, the height (added to the base) and the movement z.

Joint stream: the first word's low 12 bits are the widths of x, y, z (4 bits each), then
keyframes: 8 bits (low nibble: number of frames to reach the key; high nibble: easing
curve), then the key's absolute rotation x, y, z (4096 = a full turn). Each frame the joint
is at base + step * curve(t), where base is the previous key and step the (shortest) turn
to the next one.

Rotation of a joint: Rz(z) . Ry(y) . Rx(x), relative to its parent (the game's
RotMatrixZYX), on top of the model's rest pose (where no joint is rotated). The game runs
motions at 30 frames per second.

The easing curves are a table of 15 curves x 64 steps in the game's executable; read_curves()
finds it there. Without it, every curve is a straight line (the in-betweens differ slightly,
the keys don't).
"""
import struct

import numpy as np

FPS = 30
N_CURVES, CURVE_STEPS = 15, 64
_LINEAR_ROW = 7                                  # the one straight-line curve of the table


class OarError(ValueError):
    pass


class Motion:
    def __init__(self, frames, rots, root):
        self.frames = frames        # number of frames
        self.rots = rots            # (frames, n_joint, 3) int, 4096 = full turn
        self.root = root            # (frames, 3): accumulated movement x, height, movement z


class Oar:
    def __init__(self, data):
        if len(data) < 16:
            raise OarError("truncated .oar")
        self.n_joint, self.n_motion = struct.unpack_from("<2I", data, 4)
        if not (1 <= self.n_joint <= 128 and 0 <= self.n_motion <= 4096):
            raise OarError("implausible .oar header (%d joints, %d motions)" % (self.n_joint, self.n_motion))
        n_tab = (self.n_joint + 2) * self.n_motion
        if 16 + 2 * n_tab > len(data):
            raise OarError("truncated .oar table")
        words = np.frombuffer(data, "<u2", (len(data) - 16) // 2, 16)
        self.table = words[:n_tab].reshape(self.n_motion, self.n_joint + 2).astype(int)
        # two spare words so a field ending on the last word can still be read
        self.archive = np.concatenate([words[n_tab:], np.zeros(2, np.uint16)]).astype(np.int64)


class _Bits:
    def __init__(self, words, pos, bit):
        self.w, self.pos, self.bit = words, pos, bit

    def read(self, n, signed=True):
        if n <= 0:
            return 0
        if self.pos + 1 >= len(self.w):
            raise OarError("stream runs past the end of the archive")
        v = (int(self.w[self.pos]) | (int(self.w[self.pos + 1]) << 16)) >> self.bit
        v &= (1 << n) - 1
        if signed and v & (1 << (n - 1)):
            v -= 1 << n
        self.bit += n
        if self.bit >= 16:
            self.pos += 1
            self.bit -= 16
        return v


def _wrap(d):
    """Angle difference to the shortest turn, in -2048..2047."""
    return ((d + 2048) & 4095) - 2048


def _curve_value(curves, curve, t):
    """Easing at step t (0..64) of a key, 4096 = reached."""
    if t >= CURVE_STEPS:
        return 4096
    if curves is None or curve >= N_CURVES:
        return (t * 4096) // CURVE_STEPS
    return int(curves[curve][t])


def decode(oar, index, curves=None):
    """Motion number `index` of an Oar, frame by frame."""
    frames = int(oar.table[index, 0])
    if frames <= 0 or frames > 100000:
        raise OarError("motion %d: implausible frame count %d" % (index, frames))
    arc = oar.archive

    # root stream
    off = int(oar.table[index, 1])
    if off + 2 >= len(arc):
        raise OarError("motion %d: bad root offset" % index)
    base_y = int(arc[off]) - (0x10000 if arc[off] & 0x8000 else 0)
    rb = _Bits(arc, off + 1, 0)
    hdr = rb.read(16, signed=False)
    wx, wy, wz = hdr & 15, (hdr >> 4) & 15, (hdr >> 8) & 15

    # joint streams
    joints = []
    for j in range(oar.n_joint):
        off = int(oar.table[index, 2 + j])
        if off >= len(arc) - 2:
            raise OarError("motion %d: bad offset for joint %d" % (index, j))
        hdr = int(arc[off]) & 0xFFF
        jb = _Bits(arc, off, 12)
        widths = (hdr & 15, (hdr >> 4) & 15, (hdr >> 8) & 15)
        joints.append([jb, widths, None, None, 0, 0, 0])   # bits, widths, base, step, dur, curve, left

    def next_key(js):
        b = js[0].read(8, signed=False)
        dur, curve = b & 15, b >> 4
        key = [js[0].read(w) for w in js[1]]
        js[4], js[5], js[6] = dur, curve, dur - 1
        return key

    for js in joints:
        key = next_key(js)
        # the game blends from whatever pose the joint was in; start from the first key
        js[2] = [k & 4095 for k in key]
        js[3] = [0, 0, 0]

    rots = np.zeros((frames, oar.n_joint, 3), np.int32)
    root = np.zeros((frames, 3), np.int32)
    mx = mz = 0
    for f in range(frames):
        last = f == frames - 1
        dx, dy, dz = rb.read(wx), rb.read(wy), rb.read(wz)
        mx += dx
        mz += dz
        root[f] = (mx, base_y + dy, mz)
        for j, js in enumerate(joints):
            dur, left = js[4], js[6]
            interp = 65536 // max(dur, 1)
            t = (interp * (dur - left)) >> 10
            k = _curve_value(curves, js[5], t)
            rot = [(js[2][a] + ((js[3][a] * k) >> 12)) & 4095 for a in range(3)]
            js[6] -= 1
            if js[6] < 0:
                js[2] = rot
                if not last:
                    key = next_key(js)
                    js[3] = [_wrap(key[a] - rot[a]) for a in range(3)]
                else:
                    js[3] = [0, 0, 0]
            rots[f, j] = rot
    return Motion(frames, rots, root)


def read_curves(exe):
    """The easing-curve table, found in the game's executable (bytes) by its one straight
    line (step i = 64 i + 15). [15][64] ints, or None."""
    sig = struct.pack("<64H", *[64 * i + 15 for i in range(CURVE_STEPS)])
    pos = exe.find(sig)
    while pos >= 0:
        start = pos - _LINEAR_ROW * CURVE_STEPS * 2
        if start >= 0 and start + N_CURVES * CURVE_STEPS * 2 <= len(exe):
            tab = np.frombuffer(exe, "<u2", N_CURVES * CURVE_STEPS, start).reshape(N_CURVES, CURVE_STEPS)
            if (np.diff(tab.astype(int), axis=1) >= 0).all() and tab.max() <= 4096:
                return tab.astype(int).tolist()
        pos = exe.find(sig, pos + 1)
    return None


# ----------------------------------------------------------------------------- maths

def _rx(a):
    s, c = np.sin(a), np.cos(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    s, c = np.sin(a), np.cos(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    s, c = np.sin(a), np.cos(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_matrix(r):
    """3x3 rotation of a joint from its angles (x, y, z), 4096 = a full turn."""
    a = np.asarray(r, float) * (2 * np.pi / 4096)
    return _rz(a[2]) @ _ry(a[1]) @ _rx(a[0])


def quat(m):
    """Unit quaternion (x, y, z, w) of a rotation matrix."""
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)
