"""The building's blocks as they stand on the photo: how wide each is, how high its walls go, how its
roof runs and how steep it is.

A reading gives those in metres, which are guesses; asked to outline the blocks (`BLOCKS`), the
vision model draws them nearly exactly. `settle` cleans the outlines up (a block cut into its
storeys is one block, a neighbour's house is none) and `outlined` puts them into a reading's
form: its parts become the outlined blocks, each with what the reading said of the part that
stood there.

A settled block is {"block", "roof", "storeys", "wall", "top"}: `wall` its front wall and `top` its
roof as boxes in fractions of the photo (x0, y0, x1, y1).
"""
from __future__ import annotations

import copy
import json
import math
import re

BLOCKS = """The main building in this photo is made of one or more blocks standing side by side: volumes that each have their own roof (a main block,
a wing, a garage, a tower). Outline them, from left to right; leave out neighbouring buildings. A block runs from the ground up through all of its
storeys: never cut one block into its storeys, and a porch, a dormer or a bay is not a block. For each block give two boxes: its front wall, from
the ground (behind any porch) up to where its own main roof starts, and its roof, from there up to the roof's highest point. JSON only, numbers
without quotes, one block a line: a list of
{"wall_2d": [x1, y1, x2, y2], "roof_2d": [x1, y1, x2, y2], "block": "main|wing|garage|tower|annex",
 "roof": "gable end to the camera|slope to the camera|hip|flat|pyramid|spire|cone|dome|gambrel|mansard|other", "storeys": <number>}"""
ROLES = {"main": "main", "wing": "wing", "garage": "wing", "tower": "tower", "annex": "annex"}
PITCHED = ("slope", "hip", "mansard", "pyramid", "spire", "cone")
TOPS = ("pyramid", "spire", "cone", "dome", "flat")


def objects(text: str) -> list:
    """The {...} of an answer that parse, a cut-off answer's complete ones included; numbers in quotes are numbers."""
    out = []
    for m in re.finditer(r"\{[^{}]*\}", re.sub(r'"(-?\d+(?:\.\d+)?)"', r"\1", str(text or ""))):
        try:
            out.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            continue
    return out


def box_of(v) -> list | None:
    """A box in thousandths as fractions, or None when it is none."""
    if not (isinstance(v, list) and len(v) == 4 and all(isinstance(q, (int, float)) for q in v)):
        return None
    b = [min(1.0, max(0.0, q / 1000.0)) for q in v]
    return b if b[2] - b[0] > 0.005 and b[3] - b[1] > 0.005 else None


def _across(a, b) -> float:
    """How much of the narrower of two boxes lies over the other, across."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) / max(1e-6, min(a[2] - a[0], b[2] - b[0]))


def settle(text: str, mask) -> list:
    """The blocks of an answer that can be true, from left to right. `mask`: the building's pixels."""
    h, w = mask.shape
    blocks = []
    for o in objects(text):
        wall, top = box_of(o.get("wall_2d")), box_of(o.get("roof_2d"))
        if wall is None:
            continue
        if top and wall[1] - top[3] > 0.02 and _across(wall, top) > 0.8:
            wall[1] = top[3]                           # only its lowest storey was outlined: walls go up to the roof
        x0, y0, x1, y1 = (int(wall[0] * w), int(wall[1] * h), int(math.ceil(wall[2] * w)), int(math.ceil(wall[3] * h)))
        if mask[y0:y1, x0:x1].mean() < 0.3:             # another building, or none
            continue
        try:
            storeys = max(1, min(120, int(o.get("storeys") or 1)))
        except (TypeError, ValueError):
            storeys = 1
        blocks.append({"block": str(o.get("block") or "wing").lower(), "roof": str(o.get("roof") or "").lower(),
                       "storeys": storeys, "wall": wall, "top": top})
    # one block cut into its storeys: the same width, one on the other
    blocks.sort(key=lambda b: b["wall"][1])
    kept = []
    for b in blocks:                                   # a gable's end no higher than the rest is a wing's, not a tower's
        if b["block"] == "tower" and "gable end" in b["roof"] and b["storeys"] <= max((q["storeys"] for q in blocks if q is not b), default=0) \
                and b["wall"][2] - b["wall"][0] > 0.6 * (b["wall"][3] - b["wall"][1]) * h / w:
            b["block"] = "wing"
    for b in blocks:
        for a in kept:
            if "tower" not in (a["block"], b["block"]) and _across(a["wall"], b["wall"]) > 0.8 \
                    and b["wall"][1] > a["wall"][1] + 0.5 * (a["wall"][3] - a["wall"][1]):
                if b["top"] and b["storeys"] < a["storeys"] and b["top"][3] - b["top"][1] > 0.1 * (a["wall"][3] - a["wall"][1]) \
                        and b["top"][1] > a["wall"][1] + 0.2 * (a["wall"][3] - a["wall"][1]):
                    a.setdefault("ahead", []).append(b)             # under a roof of its own: it stands before it
                if b["wall"][3] > a["wall"][3] + 0.01:
                    # (an upper storey's number may already count the ones below it)
                    a["storeys"] = max(a["storeys"], b["storeys"] + (a["storeys"] == 1))
                    a["wall"][3] = b["wall"][3]
                break
        else:
            kept.append(b)
    if not kept:
        return []
    # what stands on a roof (a cupola, a clock turret) is no block of its own
    foot = max(b["wall"][3] for b in kept)
    tall = foot - min(b["wall"][1] for b in kept)
    kept = [b for b in kept if not (b["wall"][3] < foot - 0.3 * tall and b["wall"][3] - b["wall"][1] < 0.4 * tall and any(
        q is not b and _across(b["wall"], q["wall"]) > 0.8 and q["wall"][3] > b["wall"][3] + 0.1 * tall for q in kept))]
    kept = [b for b in kept if not any(q is not b and _side_of(b, q, tall) for q in kept)]
    for b in kept:                                     # a tower that rises behind a roof stands on the ground too
        if b["block"] == "tower":
            b["behind"] = next((q for q in kept if q["block"] != "tower" and q["wall"][0] - 0.02 < b["wall"][0] and b["wall"][2] < q["wall"][2] + 0.02
                                and b["wall"][3] < q["wall"][3] - 0.2 * (q["wall"][3] - q["wall"][1])), None)
            b["wall"][3] = max(b["wall"][3], foot - 0.1 * tall)
        wall, top = b["wall"], b["top"]
        if top and _across(wall, top) > 0.8:           # its roof was outlined as wall too: the wall ends at the eave
            gable = any(r in b["roof"] for r in ("gable end", "gambrel"))
            # (a gable's eaves hang out past the wall and below where the slope meets it)
            eave = top[1] + (top[3] - top[1]) * min(1.0, (wall[2] - wall[0]) / (top[2] - top[0])) if gable else top[3]
            over = (eave - wall[1]) / (wall[3] - wall[1])
            if 0.1 < over < 0.75 and gable or 0.1 < over < 0.6 and abs(top[1] - wall[1]) < 0.03 and any(r in b["roof"] for r in PITCHED):
                wall[1] = eave
    kept.sort(key=lambda b: b["wall"][0] + b["wall"][2])
    return _apart(kept)


def to_ground(blocks: list, porches: list, doors: list, foot: float) -> list:
    """The blocks with their walls down to the ground where only what shows above a porch was outlined: `porches`
    the boxes (fractions of the photo) of those that stand on the ground, `doors` the doors' (a porch's steps come
    further down the photo than the wall behind them), `foot` the building's lowest row."""
    for b in blocks:
        x0, y0, x1, y1 = b["wall"]
        for q in porches:
            low = min(q[3], foot, *([max(near)] if (near := [d[3] for d in doors if q[0] < (d[0] + d[2]) / 2 < q[2]
                                                              and q[1] < d[3]]) else []))
            if min(x1, q[2]) - max(x0, q[0]) > 0.5 * (x1 - x0) and q[1] < y1 + 0.03 and y0 < q[1] and low - y1 > 0.2 * (y1 - y0):
                b["wall"][3] = max(b["wall"][3], low)
    return blocks


def _side_of(b: dict, q: dict, tall: float) -> bool:
    """Whether an outlined block is only the side wall of the one next to it: narrow, touching it, as high as it."""
    if b["block"] == "tower" or q["block"] == "tower":
        return False
    wide = [v["wall"][2] - v["wall"][0] for v in (b, q)]
    touch = min(abs(b["wall"][0] - q["wall"][2]), abs(b["wall"][2] - q["wall"][0]))
    return wide[0] < 0.3 * wide[1] and touch < 0.02 and abs(b["wall"][1] - q["wall"][1]) < 0.08 * tall


def _apart(blocks: list) -> list:
    """The blocks side by side: where a tower stands before another block, that one ends at it."""
    for b in blocks:
        b["span"] = [b["wall"][0], b["wall"][2]]
    for i, a in enumerate(blocks):
        for b in blocks[i + 1:]:
            lap = a["span"][1] - b["span"][0]
            if lap <= 0:
                continue
            wide_a, wide_b = a["span"][1] - a["span"][0], b["span"][1] - b["span"][0]
            if wide_a <= wide_b:                       # the narrower keeps its width
                b["span"][0] = min(b["span"][1], a["span"][1])
            else:
                a["span"][1] = max(a["span"][0], b["span"][0])
    out = [b for b in blocks if b["span"][1] - b["span"][0] > 0.02]
    for k, b in enumerate(out):                        # behind the end of a block: that one's front runs on before it
        q = b.pop("behind", None)
        n = next((n for n, o in enumerate(out) if o is q), None)
        if n is not None and abs(n - k) == 1 and "whole" not in q:
            b["within"] = n
            q["whole"] = [min(q["span"][0], b["span"][0]), max(q["span"][1], b["span"][1])]
    return out


def _under(parts: list) -> list:
    """Where each of a form's parts stands across the building, (0-1, 0-1)."""
    wide = [max(1.0, float(p.get("width_m") or p.get("share") or 1.0)) for p in parts]
    at, out = 0.0, []
    for v in wide:
        out.append((at / sum(wide), (at + v) / sum(wide)))
        at += v
    return out


def source_of(blocks: list, parts: list) -> list:
    """For each outlined block, the number of the form's part that stands there."""
    if len(blocks) == len(parts):
        return list(range(len(parts)))
    left, right = min(b["span"][0] for b in blocks), max(b["span"][1] for b in blocks)
    spans = [((b["span"][0] - left) / (right - left), (b["span"][1] - left) / (right - left)) for b in blocks]
    stood = _under(parts)
    lap = lambda a, b: max(0.0, min(a[1], b[1]) - max(a[0], b[0])) / max(1e-6, min(a[1] - a[0], b[1] - b[0]))  # noqa: E731
    source = []
    for b, s in zip(blocks, spans):
        tower = b["block"] == "tower"
        source.append(max(range(len(parts)), key=lambda k: (lap(s, stood[k]) + 0.6 * (
            (str(parts[k].get("part")) == "tower") == tower), -abs(sum(s) - sum(stood[k])))))
    return source


def outlined(form: dict, blocks: list, aspect: float, fronts: list | None = None, deep: float = 0.0) -> dict | None:
    """A form with its parts as outlined, or None when the outlines say nothing it can use. `aspect`: the
    photo's width over its height; `fronts` where the walls stand in 3D, `deep` how deep the building is (`plan_of`). Each part keeps "from", the number of the
    reading's part it is."""
    parts = [p for p in form.get("parts") or [] if isinstance(p, dict)]
    if not blocks or not parts or form.get("units") or len(blocks) > 6:
        return None
    if form.get("open_sides") or any(str(p.get("shape") or "box") != "box" and p.get("part") != "tower" for p in parts):
        return None                                    # a round building is not its front's width
    if sum(p.get("part") == "tower" for p in parts) > sum(b["block"] == "tower" for b in blocks):
        return None                                    # a tower the reading saw was not outlined
    left, right = min(b["span"][0] for b in blocks), max(b["span"][1] for b in blocks)
    spans = [((b["span"][0] - left) / (right - left), (b["span"][1] - left) / (right - left)) for b in blocks]
    source = source_of(blocks, parts)
    # metres a photo's height is, from the widths the reading gives
    read_w = sum(float(p.get("width_m") or 0) for p in parts)
    if read_w <= 0 or any(not p.get("eave_m") for p in parts):
        return None
    unit = read_w / ((right - left) * aspect)
    from .plan3d import STEP, plan_of
    plan = None if form.get("grand") or form.get("stages") else plan_of(blocks, fronts, deep)
    whole = sum(q["wide"] for q in plan) if plan else read_w
    new, used = [], set()
    size = [(spans[k][1] - spans[k][0]) * (b["wall"][3] - b["wall"][1]) for k, b in enumerate(blocks)]
    if len(blocks) == len(parts):                      # the reading's own main part stays it
        roles = [str(p.get("part") or "wing") for p in parts]
    else:
        first = max(range(len(blocks)), key=lambda k: (blocks[k]["block"] == "main", blocks[k]["block"] != "tower", size[k]))
        roles = ["main" if k == first else "wing" if b["block"] == "main" else ROLES.get(b["block"], "wing")
                 for k, b in enumerate(blocks)]
    for k, (b, src) in enumerate(zip(blocks, source)):
        p = copy.deepcopy(parts[src])
        p["from"] = src
        wide, high = (b["span"][1] - b["span"][0]) * aspect * unit, (b["wall"][3] - b["wall"][1]) * unit
        p["part"] = roles[k]
        if float(p.get("depth_m") or 0) <= 0:
            p["depth_m"] = float(parts[src].get("width_m") or wide)
        p.update(width_m=round(wide, 2), eave_m=round(high, 2), storeys=b["storeys"], share=round(100 * wide / read_w, 1))
        if src in used:                                # the reading saw these two as one: one of them has its doors
            p["front"] = dict(p.get("front") or {}, door=False, garage_doors=0)
            p["side_garage_doors"] = 0
        used.add(src)
        if plan:                                       # as wide as it is in 3D, and as far forward; its back stays where it was
            on = plan[k]
            p.update(width_m=on["wide"], eave_m=on["eave"], share=round(100 * on["wide"] / whole, 1),
                     forward_m=on["forward"] if abs(on["forward"]) >= STEP * whole / 2 else 0)
            p["depth_m"] = round(on["deep"] if on["deep"] else float(p["depth_m"]) * whole / read_w + max(0.0, p["forward_m"]), 2)
            if any(source[n] == src and "gable end" in q["roof"] for n, q in enumerate(blocks) if n != k) and "gable end" not in b["roof"]:
                p["roof_seen"] = dict(p.get("roof_seen") or {}, front_top="eave")      # the gable read on its front is the next block's
        before = [q for q in b.get("ahead") or [] if q["top"]]
        on = plan[k]["ahead"][0] if plan and plan[k]["ahead"] else None
        if before and on:                              # (how far it stands out is only known measured)
            q = before[0]
            p["ahead"] = {"from": on["from"], "to": on["to"], "forward_m": round(max(1.5, on["forward"]), 2), "eave_m": on["eave"],
                          "roof": "gable" if "gable end" in q["roof"] else "hip", "garage": q["block"] == "garage"}
        if form.get("grand"):                          # how far its eave is under the entrance front's
            front = max(blocks, key=lambda q: (q["block"] == "main", size[blocks.index(q)]))
            p["below_m"] = round((b["wall"][1] - front["wall"][1]) * unit, 2)
        if b.get("within") is not None:
            p["within"] = b["within"]
            p["front"] = dict(p.get("front") or {}, door=False, garage_doors=0)
        _roof(p, b, unit, aspect)
        new.append(p)
    return dict(form, parts=new, **({"planned": True} if plan else {"drawn": True} if (form.get("grand") or {}).get("straight") else {}))      # (seen straight on, its outlines are its proportions)


def _roof(p: dict, b: dict, unit: float, aspect: float) -> None:
    """A part's roof as outlined: which way it faces, its kind where the outline is sure of it, and its slope."""
    seen, roof = dict(p.get("roof_seen") or {}), b["roof"]
    rise = (b["top"][3] - b["top"][1]) * unit if b["top"] else 0.0
    # (the two boxes may overlap: the roof is what is above the wall)
    rise = min(rise, max(0.0, (b["wall"][1] - b["top"][1]) * unit) + 0.35 * rise) if b["top"] else 0.0
    if p["part"] == "tower":
        if any(t in roof for t in TOPS):
            seen["tower_top"] = next(t for t in TOPS if t in roof)
        p["roof_seen"] = seen
        return
    if "gable" in roof or "gambrel" in roof:
        seen["front_top"] = "triangle"
        seen.pop("ends", None)
        p.update(roof="gambrel" if "gambrel" in roof or p.get("roof") == "gambrel" else "gable", roof_ends="triangle", ridge="perpendicular")
        wide = (b["top"][2] - b["top"][0]) * aspect * unit if b["top"] else 0.0
        if rise > 0 and wide > 0:
            p["pitch_deg"] = round(math.degrees(math.atan(2.0 * rise / wide)), 1)
            seen.pop("pitch", None)
    elif "slope" in roof or "hip" in roof:
        if seen.get("front_top") != "both":
            seen["front_top"] = "eave"
        p["ridge"] = "parallel"
        if str(p.get("roof")) in ("flat", "not_visible", "none"):
            p["roof"] = "hip" if "hip" in roof else "gable"
        # seen from below a slope looks lower than it is: what shows is the least it rises
        least = math.degrees(math.atan(2.0 * rise / max(1.0, float(p.get("depth_m") or 8.0))))
        if least > {"low": 22, "medium": 37, "steep": 90}.get(seen.get("pitch"), float(p.get("pitch_deg") or 30)):
            p["pitch_deg"] = round(min(least, 50.0), 1)
            seen.pop("pitch", None)
    elif "flat" in roof:
        seen["front_top"] = "flat"
        p["roof"] = "flat"
    p["roof_seen"] = seen


def ask_outlines(vlm, image) -> dict:
    """The answers about a photo's blocks and about what stands out from its front (`porches.PORCHES`)."""
    from .describe import ask
    from .porches import PORCHES
    return {"blocks": ask(*vlm, image, BLOCKS, 1200), "porches": ask(*vlm, image, PORCHES, 1200)}


def colours(rgb, mask, blocks: list, skip=None) -> dict:
    """The photo's colours as `segment.part_colours` gives them, each part's from its own outlined wall and roof;
    "exact": they are those zones' alone, so a colour brighter than its name is believed. `mask`: the building without what stands before it, `skip` its windows."""
    import numpy as np

    from .segment import lab_colours, palette
    h, w = mask.shape
    keep, parts, zones = (mask & ~skip if skip is not None else mask), {}, {"wall": [], "roof": []}

    def common(box):
        (x0, x1), (y0, y1) = ((int(box[k] * n), int(box[k + 2] * n)) for k, n in ((0, w), (1, h)))
        sel = keep[y0:y1, x0:x1]
        if sel.sum() < 60:
            return None
        pal = palette(lab_colours(rgb[y0:y1, x0:x1][sel]))
        return tuple(float(v) for v in pal["centres"][int(np.argmax(pal["weights"]))]), int(sel.sum())
    for k, b in enumerate(blocks):
        out, (x0, y0, x1, y1) = {}, b["wall"]
        x0, x1 = b["span"]
        dx, dy = 0.05 * (x1 - x0), 0.08 * (y1 - y0)
        got = common([x0 + dx, y0 + dy, x1 - dx, y1 - dy])
        if got:
            out["wall"] = got[0]
            zones["wall"].append(got)
        if b["top"] and not ("gable" in b["roof"] or "flat" in b["roof"] or "gambrel" in b["roof"]):
            t = b["top"]
            low, wide = min(t[3], y0), t[2] - t[0]
            if low - t[1] > 0.015:                    # the middle of its slope, clear of the sky and the eave
                got = common([t[0] + 0.2 * wide, t[1] + 0.25 * (low - t[1]), t[2] - 0.2 * wide, low - 0.1 * (low - t[1])])
                if got:
                    out["roof"] = got[0]
                    zones["roof"].append(got)
        parts[k] = out
    found = {name: max(v, key=lambda g: g[1])[0] for name, v in zones.items() if v}
    return dict(found, parts=parts, exact=True)
