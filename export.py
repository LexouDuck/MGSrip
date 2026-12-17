"""
Turn a parsed MGS model into files:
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
import io
import json
import os
import struct
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image

import joints
import oar as oarmod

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


# ----------------------------------------------------------------------------- textures

def png_bytes(rgba):
    bio = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(bio, "PNG")
    return bio.getvalue()


def write_textures(folder, mesh):
    done = set()
    for m in mesh.materials:
        if m.tex is not None and m.tex_file not in done:
            done.add(m.tex_file)
            with open(os.path.join(folder, m.tex_file), "wb") as f:
                f.write(png_bytes(m.tex.rgba))


# ----------------------------------------------------------------------------- glTF

class _Buf:
    def __init__(self):
        self.data = bytearray()
        self.views, self.accessors = [], []

    def view(self, raw, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        v = dict(buffer=0, byteOffset=len(self.data), byteLength=len(raw))
        if target:
            v["target"] = target
        self.data += raw
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, arr, ctype, typ, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        a = dict(bufferView=self.view(arr.tobytes(), target), componentType=ctype,
                 count=int(arr.shape[0]), type=typ)
        if minmax:
            a["min"] = [float(x) for x in arr.reshape(arr.shape[0], -1).min(axis=0)]
            a["max"] = [float(x) for x in arr.reshape(arr.shape[0], -1).max(axis=0)]
        self.accessors.append(a)
        return len(self.accessors) - 1


def _gltf_doc(mesh, embed=False, extras=None):
    buf = _Buf()
    images, textures, materials, used_ext = [], [], [], set()
    tex_of = {}
    for m in mesh.materials:
        mat = dict(name=m.name, pbrMetallicRoughness=dict(metallicFactor=0.0, roughnessFactor=1.0))
        if m.tex is not None:
            if m.tex_file not in tex_of:
                if embed:
                    images.append(dict(name=m.tex_file[:-4], mimeType="image/png",
                                       bufferView=buf.view(png_bytes(m.tex.rgba))))
                else:
                    images.append(dict(name=m.tex_file[:-4], uri=m.tex_file))
                textures.append(dict(sampler=0, source=len(images) - 1))
                tex_of[m.tex_file] = len(textures) - 1
            mat["pbrMetallicRoughness"]["baseColorTexture"] = dict(index=tex_of[m.tex_file])
        if m.alpha < 1.0:
            mat["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 1.0, 1.0, m.alpha]
        if m.alpha_mode != "OPAQUE":
            mat["alphaMode"] = m.alpha_mode
            if m.alpha_mode == "MASK":
                mat["alphaCutoff"] = 0.5
        if m.bothface:
            mat["doubleSided"] = True
        if m.unlit:
            mat["extensions"] = {"KHR_materials_unlit": {}}
            used_ext.add("KHR_materials_unlit")
        materials.append(mat)

    prims = []
    for mi, p in enumerate(mesh.prims):
        if not len(p["idx"]):
            continue
        attrs = dict(POSITION=buf.accessor(p["pos"].astype(np.float32), 5126, "VEC3", 34962, True),
                     NORMAL=buf.accessor(p["nrm"].astype(np.float32), 5126, "VEC3", 34962),
                     TEXCOORD_0=buf.accessor(p["uv"].astype(np.float32), 5126, "VEC2", 34962))
        if mesh.rigged:
            n = len(p["pos"])
            joints = np.zeros((n, 4), np.uint16 if len(mesh.joint_names) > 255 else np.uint8)
            joints[:, 0] = p["joint"]
            weights = np.zeros((n, 4), np.float32)
            weights[:, 0] = 1.0
            attrs["JOINTS_0"] = buf.accessor(joints, 5123 if joints.dtype == np.uint16 else 5121, "VEC4", 34962)
            attrs["WEIGHTS_0"] = buf.accessor(weights, 5126, "VEC4", 34962)
        idx = p["idx"].reshape(-1)
        ityp = (np.uint16, 5123) if idx.max() < 65535 else (np.uint32, 5125)
        prims.append(dict(attributes=attrs, indices=buf.accessor(idx.astype(ityp[0]), ityp[1], "SCALAR", 34963),
                          material=mi, mode=4))

    nodes, scene_nodes = [], []
    skins = []
    if mesh.rigged:
        nj = len(mesh.joint_names)
        for j in range(nj):
            nodes.append(dict(name=mesh.joint_names[j],
                              translation=[float(x) for x in mesh.joint_local[j]]))
        for j in range(nj):
            p = mesh.joint_parent[j]
            if p >= 0:
                nodes[p].setdefault("children", []).append(j)
        roots = [j for j in range(nj) if mesh.joint_parent[j] < 0]
        arm = len(nodes)
        nodes.append(dict(name=mesh.name + "_armature", children=roots))
        ibm = np.zeros((nj, 4, 4), np.float32)
        for j in range(nj):
            m = np.eye(4)
            m[:3, 3] = -np.asarray(mesh.joint_world[j])
            ibm[j] = m.T                        # column-major
        skins.append(dict(name=mesh.name + "_skin", joints=list(range(nj)), skeleton=arm,
                          inverseBindMatrices=buf.accessor(ibm.reshape(nj, 16), 5126, "MAT4")))
        nodes.append(dict(name=mesh.name, mesh=0, skin=0))
        scene_nodes = [arm, len(nodes) - 1]
    else:
        nodes.append(dict(name=mesh.name, mesh=0))
        scene_nodes = [0]

    animations = []
    if mesh.rigged and mesh.anims:
        for aname, motion in mesh.anims:
            rots, trans = anim_tracks(mesh, motion)
            times = np.arange(motion.frames, dtype=np.float32) / oarmod.FPS
            t_all = t_one = None
            samplers, channels = [], []
            for j in range(len(mesh.joint_names)):
                for path, data in (("rotation", rots[:, j]), ("translation", trans[:, j])):
                    if path == "translation" and (not mesh.root_motion or mesh.joint_parent[j] >= 0):
                        continue
                    if _constant(data):
                        if t_one is None:
                            t_one = buf.accessor(times[:1], 5126, "SCALAR", minmax=True)
                        inp, data = t_one, data[:1]
                    else:
                        if t_all is None:
                            t_all = buf.accessor(times, 5126, "SCALAR", minmax=True)
                        inp = t_all
                    out = buf.accessor(data.astype(np.float32), 5126, "VEC4" if path == "rotation" else "VEC3")
                    samplers.append(dict(input=inp, output=out, interpolation="LINEAR"))
                    channels.append(dict(sampler=len(samplers) - 1, target=dict(node=j, path=path)))
            animations.append(dict(name=aname, samplers=samplers, channels=channels))

    doc = dict(asset=dict(version="2.0", generator=GENERATOR), scene=0,
               scenes=[dict(name=mesh.name, nodes=scene_nodes)], nodes=nodes,
               meshes=[dict(name=mesh.name, primitives=prims)], materials=materials,
               accessors=buf.accessors, bufferViews=buf.views)
    if skins:
        doc["skins"] = skins
    if animations:
        doc["animations"] = animations
    if images:
        doc.update(images=images, textures=textures,
                   samplers=[dict(magFilter=9728, minFilter=9728, wrapS=10497, wrapT=10497)])
    if used_ext:
        doc["extensionsUsed"] = sorted(used_ext)
    if extras:
        doc["asset"]["extras"] = extras
    return doc, bytes(buf.data)


def write_gltf(folder, mesh, extras=None):
    doc, data = _gltf_doc(mesh, extras=extras)
    doc["buffers"] = [dict(uri=mesh.name + ".bin", byteLength=len(data))]
    with open(os.path.join(folder, mesh.name + ".bin"), "wb") as f:
        f.write(data)
    with open(os.path.join(folder, mesh.name + ".gltf"), "w", newline="\n") as f:
        json.dump(doc, f, indent=1)


def write_glb(path, mesh, extras=None):
    doc, data = _gltf_doc(mesh, embed=True, extras=extras)
    while len(data) % 4:
        data += b"\0"
    doc["buffers"] = [dict(byteLength=len(data))]
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(data)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(data), 0x004E4942) + data)


# ----------------------------------------------------------------------------- OBJ

def write_obj(folder, mesh, comment=""):
    name = mesh.name
    L = ["# %s" % GENERATOR] + (["# " + c for c in comment.splitlines()] if comment else [])
    L.append("mtllib %s.mtl" % name)
    # one object per model part, faces in material runs
    faces = []                      # (part, material, prim index, tri index)
    for mi, p in enumerate(mesh.prims):
        for t, part in enumerate(p["part"]):
            faces.append((int(part), mi, t))
    faces.sort()
    vmap = {}
    pos_out, uv_out, n_out, body = [], [], [], []
    cur_part, cur_mat = None, None
    for part, mi, t in faces:
        p = mesh.prims[mi]
        if part != cur_part:
            body.append("o part_%02d" % part)
            cur_part, cur_mat = part, None
        if mi != cur_mat:
            body.append("usemtl %s" % mesh.materials[mi].name)
            cur_mat = mi
        ids = []
        for vi in p["idx"][t]:
            k = (mi, int(vi))
            if k not in vmap:
                vmap[k] = len(pos_out) + 1
                pos_out.append(p["pos"][vi])
                uv_out.append(p["uv"][vi])
                n_out.append(p["nrm"][vi])
            ids.append(vmap[k])
        body.append("f " + " ".join("%d/%d/%d" % (i, i, i) for i in ids))
    for v in pos_out:
        L.append("v %.6f %.6f %.6f" % tuple(v))
    for uv in uv_out:
        L.append("vt %.6f %.6f" % (uv[0], 1.0 - uv[1]))
    for n in n_out:
        L.append("vn %.5f %.5f %.5f" % tuple(n))
    L += body
    with open(os.path.join(folder, name + ".obj"), "w", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    M = ["# %s" % GENERATOR]
    for m in mesh.materials:
        M += ["", "newmtl %s" % m.name, "Ka 1.000 1.000 1.000",
              "Kd 1.000 1.000 1.000" if m.tex is not None else "Kd 0.800 0.800 0.800",
              "Ks 0.000 0.000 0.000", "d %.3f" % m.alpha, "illum 0" if m.unlit else "illum 1"]
        if m.tex is not None:
            M.append("map_Kd %s" % m.tex_file)
            if m.alpha_mode == "MASK":
                M.append("map_d %s" % m.tex_file)
    with open(os.path.join(folder, name + ".mtl"), "w", newline="\n") as f:
        f.write("\n".join(M) + "\n")


# ----------------------------------------------------------------------------- COLLADA

def _dae_animations(mesh):
    """Every motion one after another on one timeline (each joint's transform matrix per
    frame), each also given as an <animation_clip>."""
    name, nj = mesh.name, len(mesh.joint_names)
    times, mats, clips = [], [[] for _ in range(nj)], []
    t0 = 0
    for aname, motion in mesh.anims:
        rots, trans = anim_tracks(mesh, motion)
        start = t0
        for f in range(motion.frames):
            times.append(t0 / oarmod.FPS)
            for j in range(nj):
                q = rots[f, j]
                x, y, z, w = q
                m = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), trans[f, j, 0]],
                              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), trans[f, j, 1]],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), trans[f, j, 2]],
                              [0, 0, 0, 1]])
                mats[j].append(m)
            t0 += 1
        clips.append((aname, start / oarmod.FPS, (t0 - 1) / oarmod.FPS))
        t0 += 1                                     # one empty frame between clips
    n = len(times)
    X = ["<library_animations>"]
    for j in range(nj):
        aid = "%s-anim-%s" % (name, mesh.joint_names[j])
        X.append('<animation id="%s">' % aid)
        X.append('<source id="%s-in"><float_array id="%s-in-a" count="%d">%s</float_array><technique_common>'
                 '<accessor source="#%s-in-a" count="%d" stride="1"><param name="TIME" type="float"/></accessor>'
                 '</technique_common></source>' % (aid, aid, n, _fl(times), aid, n))
        X.append('<source id="%s-out"><float_array id="%s-out-a" count="%d">%s</float_array><technique_common>'
                 '<accessor source="#%s-out-a" count="%d" stride="16"><param name="TRANSFORM" type="float4x4"/>'
                 '</accessor></technique_common></source>' % (aid, aid, 16 * n, _fl(np.array(mats[j])), aid, n))
        X.append('<source id="%s-interp"><Name_array id="%s-interp-a" count="%d">%s</Name_array><technique_common>'
                 '<accessor source="#%s-interp-a" count="%d" stride="1"><param name="INTERPOLATION" type="name"/>'
                 '</accessor></technique_common></source>' % (aid, aid, n, " ".join(["LINEAR"] * n), aid, n))
        X.append('<sampler id="%s-s"><input semantic="INPUT" source="#%s-in"/><input semantic="OUTPUT" '
                 'source="#%s-out"/><input semantic="INTERPOLATION" source="#%s-interp"/></sampler>'
                 '<channel source="#%s-s" target="%s-%s/transform"/></animation>'
                 % (aid, aid, aid, aid, aid, name, mesh.joint_names[j]))
    X.append("</library_animations><library_animation_clips>")
    for i, (aname, st, en) in enumerate(clips):
        X.append('<animation_clip id="%s-clip%03d" name="%s" start="%.6g" end="%.6g">%s</animation_clip>'
                 % (name, i, escape(aname), st, en,
                    "".join('<instance_animation url="#%s-anim-%s"/>' % (name, jn) for jn in mesh.joint_names)))
    X.append("</library_animation_clips>")
    return X

def _fl(a, fmt="%.6g"):
    return " ".join(fmt % x for x in np.asarray(a, float).reshape(-1))


def write_dae(folder, mesh, anims=False):
    name = mesh.name
    gid = name + "-mesh"
    X = ['<?xml version="1.0" encoding="utf-8"?>',
         '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">',
         '<asset><contributor><authoring_tool>%s</authoring_tool></contributor>'
         '<created>2000-01-01T00:00:00</created><modified>2000-01-01T00:00:00</modified>'
         '<unit name="meter" meter="1"/><up_axis>Y_UP</up_axis></asset>' % GENERATOR]
    # images / effects / materials
    imgs = []
    for m in mesh.materials:
        if m.tex is not None and m.tex_file not in imgs:
            imgs.append(m.tex_file)
    img_id = {f: "img_%d" % i for i, f in enumerate(imgs)}
    if imgs:
        X.append("<library_images>" + "".join(
            '<image id="%s" name="%s"><init_from>%s</init_from></image>'
            % (img_id[f], escape(f[:-4]), escape(f)) for f in imgs) + "</library_images>")
    X.append("<library_effects>")
    for i, m in enumerate(mesh.materials):
        X.append('<effect id="fx_%d"><profile_COMMON>' % i)
        if m.tex is not None:
            X.append('<newparam sid="surf"><surface type="2D"><init_from>%s</init_from></surface></newparam>'
                     '<newparam sid="samp"><sampler2D><source>surf</source><minfilter>NEAREST</minfilter>'
                     '<magfilter>NEAREST</magfilter></sampler2D></newparam>' % img_id[m.tex_file])
        X.append('<technique sid="common"><lambert>')
        if m.tex is not None:
            X.append('<diffuse><texture texture="samp" texcoord="UVMap"/></diffuse>')
        else:
            X.append('<diffuse><color>0.8 0.8 0.8 1</color></diffuse>')
        if m.alpha_mode != "OPAQUE" and m.tex is not None:
            X.append('<transparent opaque="A_ONE"><texture texture="samp" texcoord="UVMap"/></transparent>')
        X.append('<transparency><float>%.3f</float></transparency>' % m.alpha)
        X.append('</lambert></technique>')
        if m.bothface:
            X.append('<extra><technique profile="GOOGLEEARTH"><double_sided>1</double_sided></technique>'
                     '<technique profile="MAX3D"><double_sided>1</double_sided></technique></extra>')
        X.append('</profile_COMMON></effect>')
    X.append("</library_effects><library_materials>")
    for i, m in enumerate(mesh.materials):
        X.append('<material id="mat_%d" name="%s"><instance_effect url="#fx_%d"/></material>'
                 % (i, escape(m.name), i))
    X.append("</library_materials>")
    # geometry: one shared vertex list, one <triangles> per material
    pos = np.concatenate([p["pos"] for p in mesh.prims]) if mesh.prims else np.zeros((0, 3))
    nrm = np.concatenate([p["nrm"] for p in mesh.prims]) if mesh.prims else np.zeros((0, 3))
    uv = np.concatenate([p["uv"] for p in mesh.prims]) if mesh.prims else np.zeros((0, 2))
    jnt = np.concatenate([p["joint"] for p in mesh.prims]) if mesh.prims else np.zeros(0, int)
    uvf = uv.copy()
    uvf[:, 1] = 1.0 - uvf[:, 1]
    nv = len(pos)
    X.append('<library_geometries><geometry id="%s" name="%s"><mesh>' % (gid, escape(name)))
    for sid, arr, stride, names in (("pos", pos, 3, "XYZ"), ("nrm", nrm, 3, "XYZ"), ("uv", uvf, 2, "ST")):
        X.append('<source id="%s-%s"><float_array id="%s-%s-a" count="%d">%s</float_array>'
                 '<technique_common><accessor source="#%s-%s-a" count="%d" stride="%d">%s'
                 '</accessor></technique_common></source>'
                 % (gid, sid, gid, sid, arr.size, _fl(arr), gid, sid, len(arr), stride,
                    "".join('<param name="%s" type="float"/>' % c for c in names)))
    X.append('<vertices id="%s-v"><input semantic="POSITION" source="#%s-pos"/></vertices>' % (gid, gid))
    base = 0
    for mi, p in enumerate(mesh.prims):
        if len(p["idx"]):
            X.append('<triangles material="mat_%d" count="%d">'
                     '<input semantic="VERTEX" source="#%s-v" offset="0"/>'
                     '<input semantic="NORMAL" source="#%s-nrm" offset="0"/>'
                     '<input semantic="TEXCOORD" source="#%s-uv" offset="0" set="0"/><p>%s</p></triangles>'
                     % (mi, len(p["idx"]), gid, gid, gid, " ".join(str(int(i) + base) for i in p["idx"].reshape(-1))))
        base += len(p["pos"])
    X.append("</mesh></geometry></library_geometries>")
    bind = "".join('<instance_material symbol="mat_%d" target="#mat_%d"><bind_vertex_input semantic="UVMap" '
                   'input_semantic="TEXCOORD" input_set="0"/></instance_material>' % (i, i)
                   for i in range(len(mesh.materials)))
    if mesh.rigged:
        nj = len(mesh.joint_names)
        cid = name + "-skin"
        ibm = []
        for j in range(nj):
            m = np.eye(4)
            m[:3, 3] = -np.asarray(mesh.joint_world[j])
            ibm.append(m)
        X.append('<library_controllers><controller id="%s"><skin source="#%s">'
                 '<bind_shape_matrix>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</bind_shape_matrix>' % (cid, gid))
        X.append('<source id="%s-j"><Name_array id="%s-j-a" count="%d">%s</Name_array><technique_common>'
                 '<accessor source="#%s-j-a" count="%d" stride="1"><param name="JOINT" type="name"/></accessor>'
                 '</technique_common></source>' % (cid, cid, nj, " ".join(mesh.joint_names), cid, nj))
        X.append('<source id="%s-ibm"><float_array id="%s-ibm-a" count="%d">%s</float_array><technique_common>'
                 '<accessor source="#%s-ibm-a" count="%d" stride="16"><param name="TRANSFORM" type="float4x4"/>'
                 '</accessor></technique_common></source>' % (cid, cid, 16 * nj, _fl(np.array(ibm)), cid, nj))
        X.append('<source id="%s-w"><float_array id="%s-w-a" count="1">1</float_array><technique_common>'
                 '<accessor source="#%s-w-a" count="1" stride="1"><param name="WEIGHT" type="float"/></accessor>'
                 '</technique_common></source>' % (cid, cid, cid))
        X.append('<joints><input semantic="JOINT" source="#%s-j"/><input semantic="INV_BIND_MATRIX" '
                 'source="#%s-ibm"/></joints>' % (cid, cid))
        X.append('<vertex_weights count="%d"><input semantic="JOINT" source="#%s-j" offset="0"/>'
                 '<input semantic="WEIGHT" source="#%s-w" offset="1"/><vcount>%s</vcount><v>%s</v>'
                 '</vertex_weights></skin></controller></library_controllers>'
                 % (nv, cid, cid, " ".join(["1"] * nv), " ".join("%d 0" % j for j in jnt)))
        X.append('<library_visual_scenes><visual_scene id="scene" name="%s">' % escape(name))

        def joint_xml(j):
            t = mesh.joint_local[j]
            kids = "".join(joint_xml(c) for c in range(nj) if mesh.joint_parent[c] == j)
            return ('<node id="%s-%s" name="%s" sid="%s" type="JOINT"><matrix sid="transform">'
                    '1 0 0 %s 0 1 0 %s 0 0 1 %s 0 0 0 1</matrix>%s</node>'
                    % (name, mesh.joint_names[j], mesh.joint_names[j], mesh.joint_names[j],
                       "%.6g" % t[0], "%.6g" % t[1], "%.6g" % t[2], kids))
        roots = [j for j in range(nj) if mesh.joint_parent[j] < 0]
        X.append('<node id="%s-armature" name="%s_armature" type="NODE">%s</node>'
                 % (name, escape(name), "".join(joint_xml(r) for r in roots)))
        X.append('<node id="%s-node" name="%s" type="NODE"><instance_controller url="#%s">%s'
                 '<bind_material><technique_common>%s</technique_common></bind_material>'
                 '</instance_controller></node>'
                 % (name, escape(name), cid, "".join("<skeleton>#%s-%s</skeleton>" % (name, mesh.joint_names[r])
                                                     for r in roots), bind))
    else:
        X.append('<library_visual_scenes><visual_scene id="scene" name="%s">' % escape(name))
        X.append('<node id="%s-node" name="%s" type="NODE"><instance_geometry url="#%s">'
                 '<bind_material><technique_common>%s</technique_common></bind_material>'
                 '</instance_geometry></node>' % (name, escape(name), gid, bind))
    X.append('</visual_scene></library_visual_scenes>')
    if anims and mesh.rigged and mesh.anims:
        X += _dae_animations(mesh)
    X.append('<scene><instance_visual_scene url="#scene"/></scene></COLLADA>')
    with open(os.path.join(folder, name + ".dae"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(X) + "\n")
