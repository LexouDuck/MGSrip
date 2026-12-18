"""
Turn a parsed MGS model into a riplib.model.Model (to_model), which riplib.export writes as:
  <name>.gltf + <name>.bin   glTF 2.0 (skinned when the model has joints)
  <name>.dae                 COLLADA 1.4.1 (same content)
  <name>.obj + <name>.mtl    Wavefront OBJ (bind pose, one object per part)
  <texture>.png              the textures, shared by all three (never embedded)
  preview.glb (optional)     a single binary glTF with the textures inside, for previews

Axes: the game's world is already right-handed and Y-up (its camera code takes
(0, -4096, 0) as "down"), so coordinates are kept as they are; characters face +Z, glTF's
"front". The PS1 draws the faces that are clockwise on screen, glTF the counter-clockwise
ones, so every face's winding is reversed.

Rigged models (characters, weapons, anything with joints) are one skinned mesh: one joint
per model part (named by joints.py: hips, chest, upperarm_L... for people, joint_NN else), each vertex bound fully to the joint whose part it belongs to (the welded
"linked" vertices to the parent part's joint, as the game draws them). The bind pose is the
model's rest pose: every joint at its stored offset from its parent, no rotation.

Materials are unlit (KHR_materials_unlit in glTF, illum 0 in OBJ; COLLADA has no portable
unlit shader, so it keeps lambert like FF9rip/FFTrip), so textures show as they are, which
is how rips are usually shown. The game itself lights its models per vertex from their
normals and the stage's lights; with lit=True (--lit) the materials are plain lit ones,
except for the parts the game draws unlit.

Semi-transparent parts: the PS1 blends the whole polygon (50% back + 50% front for most
textures); exported as alpha-blended materials with alpha 0.5 (0.25 for the "quarter"
mode), named <texture>_blend / _add / _sub / _quarter so they can be fixed up by hand.
Additive/subtractive blending can't be expressed in glTF/COLLADA/OBJ.
"""
import numpy as np

import joints
import oar as oarmod
from riplib import model as rm

GENERATOR = "mgsrip"
ABR_NAMES = ["blend", "add", "sub", "quarter"]
ABR_ALPHA = [0.5, 0.5, 0.5, 0.25]


# ----------------------------------------------------------------------------- geometry

class Material:
    def __init__(self, key, name, tex_file, tex, trans, abr, bothface, unlit):
        self.key, self.name, self.tex_file, self.tex = key, name, tex_file, tex
        self.trans, self.abr, self.bothface, self.unlit = trans, abr, bothface, unlit

    @property
    def alpha(self):
        return ABR_ALPHA[self.abr] if self.trans else 1.0

    @property
    def alpha_mode(self):
        if self.trans:
            return "BLEND"
        if self.tex is not None and self.tex.has_transparency:
            return "MASK"
        return "OPAQUE"


class Mesh:
    """Triangles of a model, grouped by material, in export space."""

    def __init__(self, name):
        self.name = name
        self.materials = []          # [Material]
        self.prims = []              # per material: dict(pos, nrm, uv, joint, idx, part)
        self.joint_names, self.joint_parent, self.joint_local, self.joint_world = [], [], [], []
        self.rigged = False
        self.anims = []              # [(name, oar.Motion)], for rigged meshes
        self.root_motion = True      # animate the root joint's position too
        self.scale = 1.0
        self.stats = {}

    @property
    def n_tris(self):
        return sum(len(p["idx"]) for p in self.prims)


def _face_normal(a, b, c):
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n)
    return n / ln if ln > 1e-12 else np.array([0.0, 1.0, 0.0])


def build_mesh(model, name, textures, scale, flip_normals=None, lit=False):
    """textures: {texid: (texture name, pcx.Texture or None)}. lit: keep lit materials
    (else every material is unlit, showing its texture as it is)."""
    mesh = Mesh(name)
    mesh.lit = lit
    mesh.scale = scale
    mesh.rigged = model.is_rigged
    nj = model.n_joints if mesh.rigged else 1
    if mesh.rigged:
        mesh.joint_names = joints.name_joints([model.joint_parent(j) for j in range(nj)], model.world[:nj])
    else:
        mesh.joint_names = ["joint_00"]
    for j in range(nj):
        p = model.joint_parent(j) if mesh.rigged else -1
        mesh.joint_parent.append(p)
        w = model.world[j] * scale if mesh.rigged else np.zeros(3)
        mesh.joint_world.append(w)
    for j in range(nj):
        p = mesh.joint_parent[j]
        mesh.joint_local.append(mesh.joint_world[j] - (mesh.joint_world[p] if p >= 0 else 0))

    mat_index = {}
    builders = []
    n_norm_dot = [0, 0]
    missing = set()
    for part in model.parts:
        if part.n_faces == 0:
            continue
        pi = part.index
        for f in range(part.n_faces):
            corners = [int(x) for x in part.vidx[f]]
            if any(c >= len(part.verts) for c in corners):
                continue
            tid = int(part.texids[f]) if part.texids is not None else None
            if tid == 0:                    # no texture: the game draws a blank placeholder
                tid = None
            tname, tex = textures.get(tid, (None, None)) if tid is not None else (None, None)
            if tid is not None and tex is None:
                missing.add(tid)
            abr = tex.abr if (tex is not None and part.trans) else 0
            unlit = part.unlit or not lit
            key = (tid, part.trans, abr, part.bothface, unlit)
            if key not in mat_index:
                base = tname or ("tex_%04x" % tid if tid is not None else "untextured")
                if tex is None and tid is not None:
                    base = "missing_" + base
                suffix = ("_" + ABR_NAMES[abr] if part.trans else "") + ("_2s" if part.bothface else "") \
                    + ("_unlit" if (lit and part.unlit) else "")
                mname = base + suffix
                tex_file = (tname + ".png") if tex is not None else None
                mat_index[key] = len(mesh.materials)
                mesh.materials.append(Material(key, mname, tex_file, tex, part.trans, abr,
                                               part.bothface, unlit))
                builders.append(dict(pos=[], nrm=[], uv=[], joint=[], idx=[], part=[], lut={}))
            b = builders[mat_index[key]]
            # corner positions (export space) and joints
            cj, cp = [], []
            for c in corners:
                j, local = model.resolve_vertex(pi, c)
                w = local + model.world[j]          # bind pose: parts at their offsets
                cj.append(j if mesh.rigged else 0)
                cp.append(np.asarray(w, float) * scale)
            # normals
            cn = []
            have_n = part.norms is not None and part.nidx is not None and len(part.norms)
            for k in range(4):
                if have_n and part.nidx[f][k] < len(part.norms):
                    cn.append(part.norms[part.nidx[f][k]])
                else:
                    cn.append(None)
            # uvs
            cuv = []
            for k in range(4):
                if part.uvs is None:
                    cuv.append((0.0, 0.0))
                    continue
                u, v = int(part.uvs[f][k][0]), int(part.uvs[f][k][1])
                if tex is not None:
                    w_, h_ = tex.width, tex.height
                    cuv.append((((u * w_) >> 8) / w_, ((v * h_) >> 8) / h_))
                else:
                    cuv.append((u / 256.0, v / 256.0))
            # game triangles (0,1,3) and (1,2,3) of the quad, winding reversed
            for tri in ((0, 3, 1), (1, 3, 2)):
                ids = [corners[t] for t in tri]
                if len(set(ids)) < 3:
                    continue
                fn = _face_normal(cp[tri[0]], cp[tri[1]], cp[tri[2]])
                out = []
                for t in tri:
                    n = cn[t] if cn[t] is not None else fn
                    if cn[t] is not None and np.linalg.norm(fn) > 0:
                        n_norm_dot[0 if np.dot(n, fn) >= 0 else 1] += 1
                    key_v = (cj[t], tuple(np.round(cp[t], 7)), tuple(np.round(n, 5)), cuv[t])
                    vi = b["lut"].get(key_v)
                    if vi is None:
                        vi = len(b["pos"])
                        b["lut"][key_v] = vi
                        b["pos"].append(cp[t])
                        b["nrm"].append(n)
                        b["uv"].append(cuv[t])
                        b["joint"].append(cj[t])
                    out.append(vi)
                b["idx"].append(out)
                b["part"].append(pi)
    # stored normals pointing the other way from the faces: turn them around
    agree, disagree = n_norm_dot
    flip = flip_normals if flip_normals is not None else (disagree > agree)
    for b in builders:
        nrm = np.array(b["nrm"], float).reshape(-1, 3)
        if flip:
            nrm = -nrm
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.where(ln > 1e-9, nrm / np.maximum(ln, 1e-9), [0, 1, 0])
        mesh.prims.append(dict(pos=np.array(b["pos"], float).reshape(-1, 3), nrm=nrm,
                               uv=np.array(b["uv"], float).reshape(-1, 2),
                               joint=np.array(b["joint"], int), idx=np.array(b["idx"], int).reshape(-1, 3),
                               part=np.array(b["part"], int)))
    mesh.stats = dict(normals_agree=agree, normals_disagree=disagree, normals_flipped=bool(flip),
                      missing_textures=sorted(missing))
    return mesh


# ----------------------------------------------------------------------------- animations

def anim_tracks(mesh, motion):
    """Per joint: (frames, 4) quaternions (x, y, z, w) and (frames, 3) translations, in the
    joint's parent space, for an oar.Motion."""
    nj = len(mesh.joint_names)
    rots = np.zeros((motion.frames, nj, 4))
    trans = np.zeros((motion.frames, nj, 3))
    for j in range(nj):
        trans[:, j] = mesh.joint_local[j]
        cache = {}
        prev = None
        for f in range(motion.frames):
            r = tuple(int(x) for x in motion.rots[f, j])
            q = cache.get(r)
            if q is None:
                q = cache[r] = oarmod.quat(oarmod.rot_matrix(r))
            if prev is not None and np.dot(q, prev) < 0:
                q = -q
            rots[f, j] = q
            prev = q
    if mesh.root_motion:
        for j in range(nj):
            if mesh.joint_parent[j] < 0:
                trans[:, j] += motion.root.astype(float) * mesh.scale
    return rots, trans


def _constant(a):
    return bool(np.allclose(a, a[:1], atol=1e-6))


# ----------------------------------------------------------------------------- riplib model

def to_model(mesh, extras=None):
    """The riplib.model.Model of a built Mesh, which riplib.export writes in every format."""
    m = rm.Model(mesh.name, source="Metal Gear Solid (PS1)", generator=GENERATOR, extras=extras)
    mats = {}
    for mat in mesh.materials:
        tex = None
        if mat.tex is not None:
            tex = rm.Texture(rm.Image(mat.tex_file[:-4], mat.tex.rgba), wrap="repeat", filter="nearest")
        mats[mat.key] = m.add_material(rm.Material(
            mat.name, tex, color=(1.0, 1.0, 1.0, mat.alpha), alpha_mode=mat.alpha_mode,
            double_sided=mat.bothface, unlit=mat.unlit, blend=ABR_NAMES[mat.abr] if mat.trans else None))
    skin = None
    if mesh.rigged:
        skin = m.add_skeleton(mesh.joint_names, mesh.joint_parent, mesh.joint_local)
    nparts = max([int(p["part"].max()) for p in mesh.prims if len(p["part"])] + [-1]) + 1
    prims = []
    for mat, p in zip(mesh.materials, mesh.prims):
        if not len(p["idx"]):
            continue
        prims.append(rm.Primitive(mats[mat.key], p["pos"], p["idx"], nrm=p["nrm"], uv=p["uv"],
                               joint=p["joint"] if mesh.rigged else None, groups=p["part"]))
    m.add_mesh(rm.Mesh(mesh.name + "_mesh", prims, group_names=["part_%02d" % i for i in range(nparts)]), skin=skin)
    if mesh.rigged:
        for aname, motion in mesh.anims:
            rots, trans = anim_tracks(mesh, motion)
            times = np.arange(motion.frames, dtype=np.float32) / oarmod.FPS
            chans = []
            for j in range(len(mesh.joint_names)):
                node = skin.joints[j]
                chans.append(rm.Channel(node, "rotation", times, rots[:, j]))
                if mesh.root_motion and mesh.joint_parent[j] < 0:
                    chans.append(rm.Channel(node, "translation", times, trans[:, j]))
            m.animations.append(rm.Animation(aname, chans, fps=oarmod.FPS, frames=motion.frames))
    return m
