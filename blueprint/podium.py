"""The wide base a tower stands on: its lowest floors, reaching out past its shaft on both sides.

The box a tower is found by is as wide as its shaft, so its cut-out ends there and its base is lost. The segmentation of
the whole photo still has it: `read` follows the tower's own pixels outwards from the foot of the shaft and gives the base
as terraces, the widest at the bottom. Buildings beside a tower look much the same to it, so a base has to reach out
to both sides, stay low and never rise again on its way out, and a close look has to say that it is the tower's
(`arbiter.settle`). `put_under` builds it: terraces that follow the plan of the tower on them, the same on all sides (a photo
shows the left and the right one), with the entrance hall outlined before them.
"""
from __future__ import annotations

import numpy as np

SKY = 2                      # ADE20K's class of the sky
FAR = 1.5                    # how far out a base may reach, in widths of the shaft; what runs on past it is a street
LOW, WIDER = 0.2, 0.75       # a base is no higher than this share of the tower, and than this share of its shaft's width: what is
                             # higher is the tower's own, a step in its side
LEAST = 0.1                  # ... and reaches out at least this share of the shaft's width on either side
TALL = 2.5                   # a tower is at least this many times as high as wide
DRUM = (25.0, 0.9)           # how much darker both ends of a round wall are than its middle (L*), and how even that is
ALIKE = 2.2                  # one side of a base reaches out at most this many times as far as the other


def _side(own: np.ndarray, sky: np.ndarray, lab: np.ndarray, edge: int, way: int, foot: int, high: int, wide: float) -> tuple | None:
    """(where a tower's wall ends, how high in pixels what belongs to it stands from there out, a pixel at a time), going out from
    column `edge` until it ends or rises again; None where it runs on out of the photo or down the street."""
    out, w, top = [], own.shape[1], min(LOW * high, WIDER * wide)
    for x in range(edge + way, edge + way * int((FAR + 0.5) * wide), way):
        if not 0 <= x < w:
            return None
        rows = np.flatnonzero(own[max(0, foot - int(0.6 * high)):foot, x][::-1])
        gap = np.flatnonzero(np.diff(rows) > 3)
        h = int(rows[gap[0] if len(gap) else -1]) + 1 if len(rows) else 0
        if not h or rows[0] > max(6, 0.6 * h):         # (trees and steps may hide its foot, not more)
            break
        h = _edge(sky, lab, x, foot - h, foot)
        if h > top and not out:                        # still the tower
            edge = x
            continue
        if len(out) >= 3 and h > 1.12 * np.median(out[-3:]) + 3:
            break                                      # it rises again: the next building
        out.append(h)
        if len(out) > FAR * wide:
            return None
    return edge, np.array(out)


def _edge(sky: np.ndarray, lab: np.ndarray, x: int, y: int, foot: int) -> int:
    """How high a column of a base stands: up to where the colour of the sky over it ends (a segmentation is a few pixels off)."""
    over = np.arange(max(0, y - 30), max(0, y - 5))
    over = over[sky[over, x]] if len(over) else over
    if len(over) >= 8:
        blue = np.median(lab[over, x], 0)
        far = max(9.0, 4.0 * float(np.median(np.linalg.norm(lab[over, x] - blue, axis=1))))
        rows = np.arange(max(0, y - 6), min(foot, y + 14))
        on = np.linalg.norm(lab[rows, x] - blue, axis=1) > far
        for k in range(len(on) - 2):
            if on[k:k + 3].all():
                return foot - int(rows[k])
    return foot - y


def read(rgb: np.ndarray, mask: np.ndarray, labels: np.ndarray, wall) -> dict | None:
    """The base of a tower whose front wall is the box `wall` (fractions of the photo): {"tiers": [[how far it reaches out, how
    high it stands], ...] from the widest up, as shares of the shaft's width and of the tower's height, "box": its pixels,
    "lab": its colour}. None for a tower without one."""
    from .segment import lab_colours
    from .stages import cut
    h, w = mask.shape
    foot = min(h, int(round(wall[3] * h)))
    rows = np.flatnonzero(mask[:foot, max(0, int(wall[0] * w)):int(wall[2] * w) + 1].any(1))
    if not len(rows):
        return None
    top, high = int(rows[0]), foot - int(rows[0])
    body = [np.flatnonzero(r) for r in mask[foot - int(0.4 * high):foot - int(0.12 * high)] if r.any()]      # its shaft
    if high < 80 or len(body) < 8:
        return None
    x0, x1 = (int(round(float(np.median([r[k] for r in body])))) for k in (0, -1))
    wide = x1 - x0 + 1
    if wide < 12 or high < TALL * wide:
        return None
    shaft = labels[foot - int(0.6 * high):foot - int(0.1 * high), x0:x1 + 1]
    kind = np.bincount(shaft[mask[foot - int(0.6 * high):foot - int(0.1 * high), x0:x1 + 1]].astype(int)).argmax()
    lab = lab_colours(rgb.astype(float))
    own, sky = (labels == kind) | mask, labels == SKY
    sides = [_side(own, sky, lab, edge, way, foot, high, wide) for edge, way in ((x0, -1), (x1, 1))]
    if any(s is None or len(s[1]) < LEAST * wide for s in sides):
        return None
    (x0, x1), sides = [s[0] for s in sides], [s[1] for s in sides]
    wide = x1 - x0 + 1
    # how far each side reaches out at each height: a base gets lower on its way out
    sides = [np.minimum.accumulate(np.array([np.median(s[max(0, k - 2):k + 3]) for k in range(len(s))])) for s in sides]
    reach = [np.array([int((s >= y).sum()) for y in range(1, int(0.6 * high))]) for s in sides]
    low = [r[max(0, int(0.02 * high) - 1)] for r in reach]
    if min(low) < LEAST * wide or max(low) > ALIKE * min(low):
        return None
    both = np.where(np.maximum(*reach) <= ALIKE * np.minimum(*reach), (reach[0] + reach[1]) / 2, np.minimum(*reach))
    both = both / wide
    up = int(np.flatnonzero(both >= 0.03)[-1]) + 1     # where the shaft is all there is
    if up > LOW * high or up < 0.01 * high:
        return None
    tiers = []
    for i, j, a, _ in cut(both[:up], False, 0.03, 4.0, max(2, round(0.004 * high))):
        if a < 0.03:
            break
        if tiers and tiers[-1][0] - a < 0.04:
            tiers[-1][1] = round(j / high, 4)
        elif not tiers or a < tiers[-1][0]:
            tiers.append([round(float(a), 4), round(j / high, 4)])
    if not tiers or tiers[0][0] < LEAST:
        return None
    box = [x0 - int(low[0]), foot - up, x1 + 1 + int(low[1]), foot]
    beside = own[box[1]:box[3], box[0]:box[2]].copy()
    beside[:, max(0, x0 - box[0]):x1 + 1 - box[0]] = False
    px = lab[box[1]:box[3], box[0]:box[2]][beside]
    return {"tiers": [[round(a * wide, 1), round(q * high, 1)] for a, q in tiers], "box": box, "shaft": [x0, x1 + 1], "top": top,
            "of": int(kind), "lab": _colour(px)}


def _colour(px: np.ndarray) -> list | None:
    return [round(float(q), 1) for q in np.median(px, 0)] if len(px) >= 20 else None


def find(kind: str, blocks: list, rgb: np.ndarray, mask: np.ndarray, labels: np.ndarray, things: list) -> dict | None:
    """`read` for a photo's outlined `blocks` where its building is one that may stand on a base: a tower outlined as one block.
    With "entrance", the box (pixels) and the colour of what is outlined before the base's foot, of `things` (boxes in pixels)."""
    from .compose import TALL_KINDS, kind_of
    from .segment import lab_colours
    if kind_of(kind) not in (*TALL_KINDS, "tower") or len(blocks) != 1:
        return None
    got = read(rgb, mask, labels, blocks[0]["wall"])
    if got is None:
        return None
    x0, y0, x1, foot = got["box"]
    near = [b for b in things if x0 < (b[0] + b[2]) / 2 < x1 and 0.05 * (x1 - x0) < b[2] - b[0] < 0.6 * (x1 - x0)
            and y0 - 0.2 * (foot - y0) < b[1] < foot - 0.15 * (foot - y0)]
    if near:
        b = max(near, key=lambda q: q[2] - q[0])
        b = [int(round(v)) for v in (b[0], b[1], b[2], max(b[3], foot))]
        m = (b[2] - b[0]) // 8
        lab = lab_colours(rgb[b[1]:foot, b[0]:b[2]].astype(float))
        got["entrance"] = {"box": b, "lab": _colour(lab[:, m:-m].reshape(-1, 3)), "shaded": shaded(lab[..., 0])}
    return got


def shaded(light: np.ndarray) -> bool:
    """Whether a wall's light falls off evenly from its middle towards both ends, as on a drum (of 405 outlined porches and walls of
    the test photos none does as clearly as `DRUM`; the vision model calls a glass drum flat)."""
    h, w = light.shape
    if w < 24 or h < 8:
        return False
    v, n = np.median(light[int(0.15 * h):int(0.8 * h)], 0), max(3, w // 12) | 1
    v = np.convolve(np.pad(v, n // 2, mode="edge"), np.ones(n) / n, "valid")
    x = np.linspace(-1, 1, w)
    left = v - np.polyval(np.polyfit(x, v, 2), x)
    alike = 1 - float((left ** 2).sum()) / max(1e-6, float(((v - v.mean()) ** 2).sum()))
    fifth = w // 5
    mid = v[2 * fifth:3 * fifth].mean()
    return bool(mid - max(v[:fifth].mean(), v[-fifth:].mean()) >= DRUM[0] and alike >= DRUM[1])


def sure(settled: dict | None) -> dict | None:
    """The base a photo's tower stands on, where a close look said that it is one."""
    base = (settled or {}).get("base")
    return base if base and base.get("is") == "base" else None


def widened(facts: dict, base: dict) -> dict:
    """A photo's facts with its building's frame as wide as the base."""
    x0, y0, x1, y1 = facts["frame"]
    b = base["box"]
    return dict(facts, frame=[min(x0, b[0]), y0, max(x1, b[2]), max(y1, b[3])], frame_first=facts.get("frame_first") or facts["frame"])


def pixels(labels: np.ndarray, base: dict) -> np.ndarray:
    """A base's pixels."""
    out = np.zeros(labels.shape, bool)
    x0, y0, x1, y1 = base["box"]
    out[y0:y1, x0:x1] = labels[y0:y1, x0:x1] == base["of"]
    return out


def without(mask: np.ndarray, base: dict) -> np.ndarray:
    """A tower's cut-out with its base only as wide as its shaft."""
    out = mask.copy()
    out[base["box"][1]:, :base["shaft"][0]] = False
    out[base["box"][1]:, base["shaft"][1]:] = False
    return out


# --- the build ------------------------------------------------------------------------------

def _steps(base: dict, across: float, up: float) -> list:
    """A base's terraces in blocks, [[out, high], ...] from the widest: each lower and wider than the next."""
    out = []
    for a, h in base["tiers"]:
        r, rows = max(1, int(round(a * across))), max(3, int(round(h * up)))
        if out and r >= out[-1][0]:
            out[-1][1] = max(out[-1][1], rows)
        elif out and rows <= out[-1][1] + 1:
            continue
        else:
            out.append([r, rows])
    return out


def _grown(m: dict, r: int) -> dict:
    """A mass's plan with its walls `r` blocks further out all round."""
    out = {"shape": m.get("shape", "box"), "x": m["x"] - r, "z": m["z"] - r, "w": m["w"] + 2 * r, "d": m["d"] + 2 * r}
    if out["shape"] == "tripod":
        _, reach, *tube = m["setbacks"][0]
        out.update(arm=m["arm"] + r, setbacks=[[0, [a + r for a in reach], (tube[0] if tube else m["arm"]) + r]])
    elif out["shape"] == "wedge":
        out["prow"] = m["prow"] + 2 * r
    elif out["shape"] == "bowed":
        out["bow"] = m["bow"]
    return out


def _walls(lab, glass: bool, table, default: str) -> dict:
    """What the walls of a terrace are built of: glass like it in a grid of lines, or the nearest block."""
    from .materials import match
    from .stages import _panes
    if glass and lab:
        rows = _panes([float(v) for v in lab])
        pane = next((b for b in rows if "glass" in b), rows[0])
        line = next((b for b in rows if "glass" not in b), "smooth_stone")
        return {"panes": [[0, [pane, line, pane]]], "decor": ["floor_lines", "curtain"], "materials": {"wall": pane, "window": pane, "trim": line, "roof": "polished_andesite", "roof_edge": line}}
    wall = match(table, None, tuple(lab), default, True) if lab else default
    return {"decor": [], "materials": {"wall": wall, "wall_base": wall}}


def _hall(lab, glass: bool, table, default: str) -> dict:
    """The same for an entrance hall: too small for a grid, so rows of two blocks that are each about its colour."""
    from .materials import WALLS, block_lab
    from .stages import LINES
    if not (glass and lab):
        return _walls(lab, glass, table, default)
    off = lambda b: float(np.linalg.norm((np.array(block_lab(b)) - np.array(lab)) * (1.0, 0.7, 0.7)))      # noqa: E731
    line, pane = min(LINES, key=off), min(WALLS["glass"], key=off)
    return {"panes": [[0, [pane, pane, line]]], "decor": ["floor_lines"], "materials": {"wall": pane, "window": pane, "trim": line, "roof": line, "roof_edge": line}}


def put_under(bp: dict, main: dict, base: dict, across: float, up: float, wall: str, table, storey_h: int) -> None:
    """The base under the mass `main` of a blueprint in the making (changed in place); `across`, `up`: how many blocks a pixel of
    the photo is across and upwards. `wall`: the tower's wall block, `table`: the blocks its walls may be of."""
    from .build import footprint
    from .spec import WALL_FEATURES
    steps = _steps(base, across, up)
    if not steps:
        return
    top, glass, sh = steps[-1][1], "glass" in wall, max(3, min(5, storey_h))
    # what the tower has on its lowest rows is inside now
    bp["openings"][:] = [o for o in bp["openings"] if o["mass"] != main["id"] or o["y"] > top]
    bp["features"][:] = [f for f in bp["features"] if f.get("mass") != main["id"] or f["kind"] not in WALL_FEATURES or int(f.get("y") or 0) > top]
    for f in [f for f in bp["features"] if f.get("mass") == main["id"] and f["kind"] == "relief" and f["y"] <= top]:
        rows = f["y"] + f["h"] - top - 1
        if rows > 0:
            f.update(y=top + 1, h=rows)
        else:
            bp["features"].remove(f)
    for k, (r, rows) in enumerate(steps):
        m = {**_grown(main, r), "id": "podium" if k == 0 else f"podium{k}", "y": main.get("y", 0), "walls": rows, "storey_h": sh, "floors": [0],
             "corner_trim": False, "roof": {"type": "flat", "overhang": 0, "parapet": 0}, **_walls(base.get("lab"), glass, table, wall)}
        bp["masses"].append(m)
        if not glass and m["shape"] != "tripod":       # shop windows all round
            for side in ("south", "north", "east", "west"):
                long = m["w"] if side in ("south", "north") else m["d"]
                n = max(1, (long - 2) // 5)
                for f in range(0, rows - sh + 1, sh):
                    if k and f + sh <= steps[k - 1][1]:
                        continue                       # behind the terrace before it
                    for q in range(n):
                        u = 1 + round((q + 0.5) * (long - 2) / n) - 1
                        bp["openings"].append({"mass": m["id"], "side": side, "kind": "window", "u": u, "y": f + 1, "w": 3, "h": sh - 2, "sill": False,
                                               "frame": False})
    first = bp["masses"][-len(steps)]
    hall = base.get("entrance") if (base.get("entrance") or {}).get("is") in ("round", "straight") else None
    door = {"mass": "podium", "side": "south", "kind": "door", "u": first["w"] // 2 - 1, "y": 1, "w": 3 if first["w"] % 2 else 2}
    if hall:
        x0, y0, x1, _ = hall["box"]
        w = max(5, 2 * int((x1 - x0) * across / 2) + 1)
        d = w if hall["is"] == "round" else max(3, w // 2)
        cx = int(round(main["x"] + (main["w"] - 1) / 2 + ((x0 + x1) / 2 - sum(base["shaft"]) / 2) * across))
        front = max((z for x, z in footprint({**first, "plinth": 0}) if x == cx), default=first["z"] + first["d"] - 1)
        rows = max(5, steps[0][1] + 1, int(round((base["box"][3] - y0) * up)))      # (as high as the terrace, its roof would run into it)
        bp["masses"].append({"id": "entrance", "shape": "round" if hall["is"] == "round" else "box", "x": cx - w // 2, "z": front - d // 2, "w": w, "d": d,
                             "y": first["y"], "walls": rows, "storey_h": sh, "floors": [0], "corner_trim": False,
                             "roof": {"type": "flat", "overhang": 0, "parapet": 0}, **_hall(hall.get("lab"), glass, table, wall)})
        door.update(mass="entrance", u=w // 2 - 1, w=3)
    bp["openings"][:] = [o for o in bp["openings"] if not (o["mass"] == door["mass"] and o["side"] == "south" and o["y"] <= 3 and
                                                           o["u"] <= door["u"] + door["w"] and o["u"] + o["w"] >= door["u"])]
    bp["openings"].append(door)

