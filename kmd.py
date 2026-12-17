"""
MGS (PS1) .kmd models and .zmd model packs.

.kmd (DG_DEF):
    i32 n_models, n_x_models, bounds[6]
    DG_MDL[n_x_models], 88 bytes each:
        u32 flag, i32 n_faces, i32 bounds[6], i32 t[3] (position relative to the parent),
        i32 parent (-1 = root), i32 extend (-1, or the index of an extra mesh drawn with
        this one), i32 n_verts, u32 verts, u32 vindices, i32 n_norms, u32 norms,
        u32 nindices, u32 uvs, u32 texids, u32 pad
    offsets are from the start of the DG_DEF.

Parts 0 .. n_models-1 are the model's joints (each one rotates/moves with the animation);
parts n_models .. n_x_models-1 are extra meshes linked from a joint's `extend` and drawn
with that joint's transform.

Every face is a quad (4 vertex indices; a triangle repeats a vertex) going round the
polygon; vertices are SVECTORs (x, y, z, pad). A vertex whose pad isn't -1 is "linked":
the game draws it where vertex number `pad` of the parent part is, which welds the joints
of a character's body together. Normals are SVECTORs scaled by 4096; uvs are 4 * (u, v)
bytes per face in 1/256ths of the face's texture (whose id, a GV_StrCode hash of the
texture name, is texids[face]).

flag: 0x2 semi-transparent, 0x4 unlit, 0x400 double-sided.

.zmd (DG_ZMD_DEF): u32 ident, n_kmd, vert_offset, body_len, then n_kmd times
{u32 id; DG_DEF (without its data)}, the data of all of them starting vert_offset bytes
after the first DG_DEF's id.
"""
import struct

import numpy as np

FLAG_TRANS = 0x2
FLAG_UNLIT = 0x4
FLAG_BOTHFACE = 0x400

MDL = struct.Struct("<Ii6i3iiii IIiIIII I".replace(" ", ""))
assert MDL.size == 88


class KmdError(ValueError):
    pass


class Part:
    def __init__(self, idx, fields, data, base, packed=False):
        (self.flag, n_faces, *b) = fields[:8]
        self.index = idx
        self.bounds = np.array(b, np.int32).reshape(2, 3)
        self.t = np.array(fields[8:11], np.float64)
        self.parent, self.extend = fields[11], fields[12]
        n_verts, o_verts, o_vidx, n_norms, o_norms, o_nidx, o_uvs, o_tex = fields[13:21]
        if not (0 <= n_faces <= 20000 and 0 <= n_verts <= 4096 and 0 <= n_norms <= 4096):
            raise KmdError("part %d: implausible counts (%d faces, %d verts, %d normals)"
                           % (idx, n_faces, n_verts, n_norms))
        self.n_faces = n_faces

        def arr(off, count, dtype, shape, always=False):
            if count == 0:
                return np.zeros(shape, dtype)
            if off == 0 and not always:
                return None
            start = base + off
            nbytes = count * np.dtype(dtype).itemsize
            if start < 0 or start + nbytes > len(data):
                raise KmdError("part %d: data at 0x%x runs past the end of the file" % (idx, off))
            return np.frombuffer(data, dtype, count, start).reshape(shape)

        v = arr(o_verts, n_verts * 4, "<i2", (n_verts, 4), always=packed)
        if v is None:
            raise KmdError("part %d: no vertex data" % idx)
        self.verts = v[:, :3].astype(np.float64)
        self.links = v[:, 3].astype(np.int32)          # -1 = own vertex, else parent vertex
        self.vidx = arr(o_vidx, n_faces * 4, np.uint8, (n_faces, 4))
        if self.vidx is None:
            raise KmdError("part %d: no face data" % idx)
        nv = arr(o_norms, n_norms * 4, "<i2", (n_norms, 4))
        self.norms = None if nv is None else nv[:, :3].astype(np.float64) / 4096.0
        self.nidx = arr(o_nidx, n_faces * 4, np.uint8, (n_faces, 4))
        self.uvs = arr(o_uvs, n_faces * 8, np.uint8, (n_faces, 4, 2))
        self.texids = arr(o_tex, n_faces, "<u2", (n_faces,))
        if self.vidx.size and int(self.vidx.max()) >= max(n_verts, 1):
            bad = int((self.vidx >= n_verts).any(axis=1).sum())
            self.bad_faces = bad
        else:
            self.bad_faces = 0

    @property
    def trans(self):
        return bool(self.flag & FLAG_TRANS)

    @property
    def bothface(self):
        return bool(self.flag & FLAG_BOTHFACE)

    @property
    def unlit(self):
        return bool(self.flag & FLAG_UNLIT)


class Model:
    def __init__(self, n_joints, parts, bounds, name=None):
        self.n_joints, self.parts, self.bounds, self.name = n_joints, parts, bounds, name
        self._joint_of = self._owners()
        self.world = self._world()

    def _owners(self):
        """Joint whose transform each part is drawn with."""
        owner = list(range(len(self.parts)))
        for j in range(min(self.n_joints, len(self.parts))):
            seen, e = set(), self.parts[j].extend
            while 0 <= e < len(self.parts) and e not in seen:
                seen.add(e)
                if e >= self.n_joints:
                    owner[e] = j
                e = self.parts[e].extend
        return owner

    def joint_of(self, part_idx):
        j = self._joint_of[part_idx]
        return j if j < self.n_joints else 0

    def joint_parent(self, j):
        p = self.parts[j].parent
        return p if 0 <= p < j or (0 <= p < self.n_joints and p != j) else -1

    def _world(self):
        w = np.zeros((self.n_joints, 3))
        for j in range(self.n_joints):
            w[j] = self._world_of(j, set())
        return w

    def _world_of(self, j, seen):
        if j in seen:
            return np.zeros(3)
        seen.add(j)
        p = self.joint_parent(j)
        base = self._world_of(p, seen) if p >= 0 else np.zeros(3)
        return base + self.parts[j].t

    @property
    def is_rigged(self):
        return self.n_joints > 1 and any(self.joint_parent(j) >= 0 for j in range(self.n_joints))

    def texture_ids(self):
        ids = set()
        for p in self.parts:
            if p.texids is not None and p.n_faces:
                ids.update(int(t) for t in p.texids)
        ids.discard(0)                      # id 0: no texture
        return sorted(ids)

    def resolve_vertex(self, part_idx, v, depth=0):
        """(joint, position in that joint's space) of vertex v of a part, following links
        to the parent part's vertices."""
        part = self.parts[part_idx]
        link = int(part.links[v])
        par = part.parent
        if link != -1 and depth < 16 and 0 <= par < len(self.parts) and par != part_idx \
                and 0 <= link < len(self.parts[par].verts):
            return self.resolve_vertex(par, link, depth + 1)
        return self.joint_of(part_idx), part.verts[v]

    def weld_gap(self):
        """Largest distance (game units, rest pose) between a linked vertex's own stored
        position and the parent vertex it's drawn at: small values confirm the linking."""
        gap = 0.0
        for i, p in enumerate(self.parts):
            for v in range(len(p.verts)):
                if p.links[v] != -1:
                    j, pos = self.resolve_vertex(i, v)
                    own = p.verts[v] + self.world[self.joint_of(i)]
                    gap = max(gap, float(np.linalg.norm(pos + self.world[j] - own)))
        return gap

    @property
    def n_faces(self):
        return sum(p.n_faces for p in self.parts)

    @property
    def n_linked(self):
        return sum(int((p.links != -1).sum()) for p in self.parts)


def _parse_def(data, def_off, data_base, name=None, packed=False):
    if def_off + 32 > len(data):
        raise KmdError("truncated header")
    n_models, n_x, *b = struct.unpack_from("<2i6i", data, def_off)
    if not (1 <= n_models <= 256 and n_models <= n_x <= 512):
        raise KmdError("implausible model counts (%d / %d)" % (n_models, n_x))
    if def_off + 32 + n_x * MDL.size > len(data):
        raise KmdError("truncated part table")
    parts = []
    for i in range(n_x):
        fields = MDL.unpack_from(data, def_off + 32 + i * MDL.size)
        parts.append(Part(i, fields, data, data_base, packed))
    model = Model(n_models, parts, np.array(b).reshape(2, 3), name)
    return model, def_off + 32 + n_x * MDL.size


def parse_kmd(data, name=None):
    return _parse_def(data, 0, 0, name)[0]


def parse_zmd(data):
    """[(id, Model)] of a .zmd model pack."""
    if len(data) < 16:
        raise KmdError("truncated .zmd")
    ident, n_kmd, vert_off, body_len = struct.unpack_from("<4I", data, 0)
    if not 0 < n_kmd < 1024:
        raise KmdError("implausible .zmd count %d" % n_kmd)
    out, p = [], 16
    base = 16 + vert_off
    for _ in range(n_kmd):
        (kid,) = struct.unpack_from("<I", data, p)
        model, p = _parse_def(data, p + 4, base, packed=True)
        out.append((kid & 0xFFFF, model))
    return out
