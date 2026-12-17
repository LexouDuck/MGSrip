"""
Joint names. The models store no joint names, so they're worked out from the skeleton's
shape in its rest pose (game axes: Y up, characters facing +Z, so their left is +X).

A humanoid skeleton is recognised as: a root (hips) with two legs going down on either
side, and a torso whose single-child chain (spine) ends at a joint (chest) with an arm on
either side and a neck/head chain going up. That's how the game's people are built, e.g.
sne_nude: hips > chest > (upperarm > forearm > hand) x 2, neck > head; (thigh > shin >
foot) x 2. Joints it can't place, and every joint of other skeletons (vehicles, animals,
doors...), keep a numbered name (joint_05). Left/right joints end in _L / _R, which
Blender's mirroring understands.
"""
import numpy as np

ARM = ["upperarm", "forearm", "hand", "fingers"]
LEG = ["thigh", "shin", "foot", "toes"]


def _chain(j, kids):
    """j and the joints below it while each has exactly one child."""
    out = [j]
    while len(kids[out[-1]]) == 1:
        out.append(kids[out[-1]][0])
    return out


def _numbered(base, k):
    return base if k == 0 else "%s%d" % (base, k)


def _limb(names, chain, parts, side):
    for k, j in enumerate(chain):
        if k < len(parts):
            names[j] = parts[k] + side
        else:
            names[j] = _numbered(parts[-1], k - len(parts) + 1) + side


def name_joints(parents, pos):
    """Names for joints given their parents (-1 = root) and rest-pose positions (n, 3)."""
    n = len(parents)
    names = ["joint_%02d" % j for j in range(n)]
    try:
        _humanoid(parents, np.asarray(pos, float), names)
    except _NotHumanoid:
        return ["joint_%02d" % j for j in range(n)]
    # unique, and keep the number of joints the rules didn't name
    seen = {}
    for j, nm in enumerate(names):
        if nm in seen:
            names[j] = "%s_%02d" % (nm, j)
        seen[names[j]] = j
    return names


class _NotHumanoid(Exception):
    pass


def _humanoid(parents, pos, names):
    n = len(parents)
    kids = [[] for _ in range(n)]
    for j, p in enumerate(parents):
        if 0 <= p < n:
            kids[p].append(j)
    roots = [j for j in range(n) if not 0 <= parents[j] < n]
    if len(roots) != 1 or n < 8:
        raise _NotHumanoid
    r = roots[0]
    span = float(np.ptp(pos[:, 1])) if n else 0.0
    if span <= 0:
        raise _NotHumanoid
    eps = 0.03 * span

    def side(j, ref):
        dx = pos[j, 0] - pos[ref, 0]
        return "_L" if dx > eps else "_R" if dx < -eps else ""

    # legs: children of the root off to a side whose chain goes down
    legs, others = [], []
    for c in kids[r]:
        ch = _chain(c, kids)
        if side(c, r) and pos[ch[-1], 1] < pos[r, 1] - 0.25 * span:
            legs.append((c, ch))
        else:
            others.append(c)
    if len(legs) != 2 or {side(c, r) for c, _ in legs} != {"_L", "_R"} or len(others) != 1:
        raise _NotHumanoid
    # torso: spine chain up to the chest, where the arms and the neck branch off
    spine = _chain(others[0], kids)
    chest = spine[-1]
    spine = spine[:-1]
    arms, center = [], []
    for c in kids[chest]:
        (arms if side(c, chest) else center).append(c)
    if len(arms) != 2 or {side(c, chest) for c in arms} != {"_L", "_R"} or not center:
        raise _NotHumanoid
    neck = max(center, key=lambda c: pos[_chain(c, kids)[-1], 1])
    head_chain = _chain(neck, kids)
    if pos[head_chain[-1], 1] <= pos[chest, 1]:
        raise _NotHumanoid

    names[r] = "hips"
    for k, j in enumerate(spine):
        names[j] = _numbered("spine", k)
    names[chest] = "chest"
    if len(head_chain) == 1:
        names[head_chain[0]] = "head"
    else:
        for k, j in enumerate(head_chain[:-1]):
            names[j] = _numbered("neck", k)
        names[head_chain[-1]] = "head"
    for c in arms:
        _limb(names, _chain(c, kids), ARM, side(c, chest))
    for c, ch in legs:
        _limb(names, ch, LEG, side(c, r))
