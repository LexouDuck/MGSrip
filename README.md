# mgsrip — batch model ripper for Metal Gear Solid (PS1)

Rips every 3D model of the PlayStation version of *Metal Gear Solid* (characters, weapons,
props, vehicles, map pieces: every `.kmd` file, and the models packed in `.zmd` files) from
the game's `STAGE.DIR` into ready-to-upload folders, one per model, each containing

| file | contents |
|---|---|
| `<name>.gltf` + `<name>.bin` | glTF 2.0: the model in its rest pose; skinned to a skeleton (one joint per model part) when it has joints, with its animations |
| `<name>.glb` | with `--formats glb`: the same in one binary glTF file |
| `<name>.dae` | with `--formats dae`: COLLADA 1.4.1, same content (animations only with `--dae-anims`) |
| `<name>.obj` / `.mtl` | with `--formats obj`: Wavefront OBJ, rest pose, one object per model part |
| `<name>.blend` | with `--formats blend`: the glTF imported into Blender, saved |
| `<texture>.png` | the model's textures, under their original names (shared by all the formats) |

and a `manifest.tsv` in the output folder listing every model (name, original file, the
stages it appears in, joint/part/polygon counts, textures, missing textures, and
`weld_gap`: how far, in game units, the welded vertices move from their stored position to
the parent vertex they're drawn at; small values mean the seams were joined as the game
does), plus `warnings.txt` when something couldn't be read.

None of the formats contain their textures: they reference the PNG files beside them,
since The Models Resource wants textures as separate files. Keep the PNGs next to the
models when moving them.

No GUI needed: plain Python 3.9+ with `numpy` and `Pillow`.

## Install

```
pip install numpy pillow
git clone https://github.com/Joy-Division/JoyDict      # optional, for real file names (see below)
```

## Usage

```
python mgsrip.py "Metal Gear Solid (Disc 1).cue" -o mgs_models
python mgsrip.py disc1.cue disc2.cue -o mgs_models               # both discs, duplicates merged
python mgsrip.py STAGE.DIR -o mgs_models                         # just the STAGE.DIR file
python mgsrip.py path/to/extracted_stages -o mgs_models          # files already extracted, see below
python mgsrip.py STAGE.DIR -o mgs_models --only "sne_*,mgrex*"   # some models only
python mgsrip.py STAGE.DIR --list                                # what would be ripped
python mgsrip.py STAGE.DIR --dump files                          # every stage's raw files
```

Inputs can be `.cue`, raw `.bin` (2352-byte sectors), `.iso`, `.bin.ecm` (decoded to a
temporary `.bin` first, in the system's temporary folder, which needs as much free space as the `.bin`), `STAGE.DIR` itself,
a folder containing `STAGE.DIR`, or a folder of already-extracted files (one sub-folder per
stage, files named either by their hash, e.g. `4d5f.kmd`, or by their real name, e.g.
`box_01.kmd`; `.dar` archives are opened). `.chd` / `.pbp` images must be converted to
`.bin/.cue` first (e.g. `chdman extractcd`). Several inputs can be given at once; a model
that's identical (same geometry, same textures) in several stages or on both discs is
written once, and `manifest.tsv` lists every stage it appears in. A `.cue` and its `.bin` given together (e.g. by
`disc_*`) are read only once, and inputs that aren't discs or game files are skipped with a
warning.

| option | effect |
|---|---|
| `-o DIR` | output folder (default `mgs_models`) |
| `--list` | list the stages and how many files of each kind they hold, then the models that would be ripped (folder and name, stage and file), write nothing and stop |
| `--dump files` | instead of ripping, write every stage's raw files to `<out>/_dump/files/<stage>/` (mgsrip reads that folder like the game) and stop |
| `--formats LIST` | what to write for each model, comma-separated: `gltf` (`.gltf` + `.bin`), `glb`, `dae`, `obj`, `blend` (made by Blender from the glTF, see `--blender`); `none` for the textures only. Default: `gltf` (`--format` is the same option) |
| `--fps N` | play the motions at N frames per second (default: 30, the game's) |
| `--no-bones` | no skeletons: rigged models are written frozen in their rest pose, without joints or motions |
| `--no-anims` | no motions |
| `--blender PATH` | the Blender program that makes the `.blend` files of `--formats blend` (default: `$BLENDER`, `blender` on the PATH, or the usual install folders) |
| `--tmp DIR` | folder for temporary files (decoded `.ecm` disc images, Blender's job lists...; default: the system's temporary folder) |
| `-v`, `--verbose` | print more: what is being done, details, and a traceback for each model that fails |
| `--names DIR` | a JoyDict clone, for real file names (default: `JoyDict` next to `mgsrip.py` or in the current folder) |
| `--extra-names FILE` | more file names to recognise (one per line, e.g. `snake.kmd`) |
| `--only LIST` | comma-separated model names, stage names or hashes to rip; `*` and `?` wildcards work |
| `--stages LIST` | only read these stages (names or wildcards) |
| `--layout L` | output folders: `category` (default) `<category>/<label>/<model>`, `stage` `<stage>/<model>`, or `flat` `<model>` (see *Folders* below) |
| `--flat` | same as `--layout flat` |
| `--scale S` | metres per game unit (default 0.001: the game works in millimetres) |
| `--keep-duplicates` | write a model again for every stage it appears in |
| `--anims matched\|all` | motions for rigged models (see *Animations*); default `matched` |
| `--no-root-motion` | don't move the root joint: walks stay in place, the body keeps its rest height |
| `--dae-anims` | put the animations in the `.dae` too (can make very large files) |
| `--exe FILE` | the game's executable (e.g. `SLUS_005.94`), for the animations' easing curves; found on the disc, or next to `STAGE.DIR`, by default |
| `--lit` | lit materials instead of unlit ones (see *Materials*) |
| `--normals auto\|keep\|flip` | the stored normals: turn them round if most point away from their faces (default), keep them, or always turn them round |
| `-q` | don't print every model / warning (warnings still go to `warnings.txt`) |

### Names

The game stores no file names, only 16-bit hashes of them. The real names come from the
[JoyDict](https://github.com/Joy-Division/JoyDict) project; clone it next to `mgsrip.py`
(or pass `--names path/to/JoyDict`). Without it every model and texture is named after its
hash (`4d5f`, `tex_a0be`).

`names_builtin.txt` adds the names the game's own code refers to (Snake, the weapons and
items, the cardboard boxes...), from the
[mgs_reversing](https://github.com/FoxdieTeam/mgs_reversing) decompilation, for files
JoyDict has no name for. JoyDict has almost no texture names, so most textures stay named
by their hash. When two different models share a name, the later ones get
the name of the stage they come from added (`name_s03a`).

### Folders

The original names are terse abbreviations (`sne_nude`, `mel_vest`, `ippanhei`, `nja_kat`),
so `labels.py` holds a table that sorts them by what they are, and by default models are
written to `<category>/<label>/<model>/`:

```
characters/Solid Snake/sne_nude/      characters/Genome Soldier/ippanhei/
characters/Meryl Silverburgh/mel_vest/ vehicles/Metal Gear REX/mgrexw/
weapons/Weapons/famas/                items/Cardboard boxes/cb_box/
maps/02a Tank hangar/02a_r1/          other/ceil_l1/
```

Categories are `characters`, `vehicles`, `weapons`, `items`, `maps` (map pieces by stage
number: `02a` holds the pieces of stage `s02a` / `d02a`, including its doors, `02a_dN`;
named after the area, see below)
and `other` (map props and cutscene objects the table doesn't know). Where possible the
table was checked against the decompilation (which character's code loads which model);
the rest goes by the abbreviations. It's a plain list of patterns, easy to extend.
Map folders (and, with `--layout stage`, stage folders) also get the area's name, read
from the game's own stage scripts: the caption the game shows on entering the area, e.g.
`- Tank hangar -` in stage `s02a`'s script gives `maps/02a Tank hangar/` (`areas.py`).
Stages whose script has no caption (cutscenes, the VR missions...) keep their number;
captions not in the Latin alphabet (the Japanese version) are skipped.

`--layout stage` sorts by the first stage a model appears in instead, `--layout flat` not
at all. The manifest has `category` and `label` columns either way.

### Output details

* **Axes and scale**: the game's own axes, which are Y up (characters face +Z), in metres
  (1 game unit = 1 mm, change with `--scale`).
* **Skeleton**: a model whose parts are linked to each other (characters, Metal Gear REX,
  the Hind, weapons with moving parts...) is one mesh skinned to a skeleton: one joint per
  part, at the part's pivot, each vertex bound fully to its
  part's joint. The game welds the seams between body parts by drawing some vertices of a
  part where a vertex of its parent part is; those vertices are bound to the parent's joint,
  so the seams stay closed when the joints are rotated. The rest pose is the pose the parts
  are stored in (no rotation). Models without linked parts (map pieces, most props) are a
  plain mesh.
* **Joint names**: the game stores none, so `joints.py` names them from the skeleton's
  shape: a skeleton built like a person (hips with a leg going down on each side, a chest
  with an arm on each side and a neck going up) gets `hips`, `spine`, `chest`, `neck`,
  `head`, `upperarm_L`, `forearm_L`, `hand_L`, `thigh_L`, `shin_L`, `foot_L`... (`_L` / `_R`
  as Blender's mirroring expects; the characters face +Z, so their left is +X). Other
  skeletons (vehicles, animals, doors), and joints of a person the rules can't place, keep
  numbered names (`joint_05`).
* **Extra meshes**: some parts aren't joints themselves but are drawn with one (the game's
  "extend" meshes); they're bound to that joint.
* **Materials**: one per texture (and per drawing mode), named after the texture. They're
  unlit by default (`KHR_materials_unlit` in glTF, `illum 0` in OBJ; COLLADA keeps `lambert`,
  having no portable unlit shader), so the textures show as they are. Unlike many PS1 games,
  MGS doesn't bake lighting into vertex colours: it lights its models per vertex at run time
  from their normals and each stage's lights, so there are no vertex colours to export;
  `--lit` gives lit materials instead (the parts the game draws unlit stay unlit). The PS1's
  colour 0 (pure black) is transparent: textures that use it get alpha-masked materials
  (`alphaMode MASK`). Semi-transparent parts get alpha-blended materials with alpha 0.5
  (0.25 for the PS1's "quarter" mode), named `<texture>_blend` / `_add` / `_sub` /
  `_quarter` after the PS1 blend mode, since additive and subtractive blending can't be
  expressed in these formats. Double-sided parts get `doubleSided` materials (`_2s`),
  unlit parts `KHR_materials_unlit` (`_unlit`). Textures are sampled with nearest-neighbour
  filtering.
* **UVs**: the game stores UVs in 1/256ths of the texture and rounds them down to whole
  texels; the export does the same.
* **Textures from elsewhere**: a model can use textures loaded by another stage (e.g. the
  resident ones loaded at start-up). mgsrip looks in the model's own stage first, then in
  `init` / resident data, then anywhere. Textures that can't be found are listed in
  `manifest.tsv` and `warnings.txt`, and the faces using them get an untextured material
  named `missing_<texture>`. Faces with texture id 0 have no texture (the game draws them with a
  blank placeholder) and get a plain `untextured` material.

### Animations

The game keeps each character's motions in `.oar` motion archives, named after the
character and often a stage (`sne_07a` = Snake's motions in `s07a`, `mel03ad`, `enemy` =
the soldiers'). By default a rigged model gets the archives named after it or after its
character (by the same label table as the folders: `sne_nude` gets every `sne_*` archive)
that have exactly as many joints as the model; identical motions found in several archives
are given once. `--anims all` gives a model every archive with the right number of joints
from the stages it appears in instead (for the models the label table doesn't know),
`--no-anims` no animations. The `animations` and `motion_archives` columns of
`manifest.tsv` list what each model got.

* glTF: one animation per motion, named `<archive>_<number>` (`sne_07a_03`), plus what the
  motion is where the game's code says so (`snake_12_run_fig`, `enemy_24_sneeze`: see
  `motion_names.py`; only Snake's main archive and the soldiers' are known), sampled at
  the game's 30 frames per second: a rotation per joint and the root joint's position.
  Every rigged model also gets `_default`, a one-frame animation of the rest pose, named so
  it sorts first (and is the one shown on import); `--no-anims` leaves it out too.
* COLLADA (with `--dae-anims`): every motion one after another on one timeline, each also
  given as an `<animation_clip>`. Characters can have hundreds of motions, so this is off
  by default: as text, they can make a `.dae` of hundreds of MB.
* OBJ: no animation (rest pose).
* Root motion: the root joint moves by the motion's own steps (walks walk) and sits at the
  motion's height above the ground (the game places a character's root that far above the
  floor), so in the animations the ground is at y = 0, while the rest pose has the root at
  the origin. `--no-root-motion` leaves the root where the rest pose has it.
* Keys are exact; between keys the game eases with curves from a table in its executable,
  which mgsrip reads from the disc (or the file given by `--exe`, or one next to
  `STAGE.DIR`). Without it the in-betweens are straight lines (a warning says so).
* Each motion starts from its first key. In the game a motion blends in from whatever pose
  the character was in, which can't be known in advance.

### Not (yet) supported

* Cutscene motion data (`DEMO.DAT`).
* Assembling whole maps: every map piece (`01a_r1`, `01a_o1`...) is ripped as its own model,
  in the map's coordinates, so the pieces of a map line up when imported together.
* The PC version (*Integral*), which uses different file formats.

## How it works

| file | |
|---|---|
| `mgsrip.py` | command line, texture lookup, duplicate merging, manifest |
| `stagedir.py` | `STAGE.DIR` stage table, stage headers (cache / nocache / resident / sound regions), `.dar` archives |
| `kmd.py` | `.kmd` models and `.zmd` model packs |
| `oar.py` | `.oar` motion archives |
| `pcx.py` | the game's `.pcx` textures (4/8-bit PCX with a PS1 upload header) |
| `names.py` | `GV_StrCode` file-name hash and JoyDict lookup |
| `names_builtin.txt` | file names from the decompilation, used when JoyDict has none |
| `labels.py` | categories and English labels for the model names, for the output folders |
| `joints.py` | joint names, from the skeleton's shape |
| `motion_names.py` | names of the motions the decompilation describes |
| `areas.py` | area names, from the captions in the stage scripts (`.gcx`) |
| `export.py` | a model as the riplib model (`riplib/model.py`), which `riplib/export.py` writes as glTF / COLLADA / OBJ |
| `riplib/` | code shared by every *rip script (FF8rip, FF9rip, FFTrip, CvSotNrip, MGSrip, MPHDSrip, SotCrip, SC2rip; the same files in each): `discimage.py` + `ecm.py` read disc images (`.cue`/`.bin`/`.iso`/`.bin.ecm`), `ndsrom.py` DS ROMs; `model.py` is the model every ripper builds before writing files (nodes, meshes, skins, materials, animations), which `export.py` writes as glTF, GLB, COLLADA and OBJ |
| `tools/make_test_stagedir.py` | builds a small made-up `STAGE.DIR` to test with |
| `tools/render_gltf.py` | software-renders a `.gltf` to a PNG (from FFTrip, plus skinning) |

The file formats were worked out from the [mgs_reversing](https://github.com/FoxdieTeam/mgs_reversing)
decompilation of the game, [Rex](https://github.com/Jayveer/Rex) and
[Codec](https://github.com/otac0n/Codec).
