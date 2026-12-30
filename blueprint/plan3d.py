"""A building's plan as the 3D measurement has it: where each block's front wall stands on the ground, and from
that what stands before the walls (a garage, a porch under a gable, a round bay), and the wall each window is on.

`measure.fronts` measures them: "fronts" (each outlined block's front wall), "spots" (each window and door), and
"items" (each outline of the drawing). `plan_of` gives the blocks' widths and steps, `openings` puts windows and doors on
the walls they were measured at, `item` does so for the drawing's outlines, `porch` and `bay` build what stands before a wall.
All of it only for buildings whose fronts stand in steps: a flat front needs none of it.
"""
from __future__ import annotations

from .spec import wall_rows

STOREY_M = 2.9           # how high a storey is taken to be where the 3D measurement gives the plan
STEP = 0.04                  # share of the building's width: a front that stands nearer than this to the next is in line with it


def cuts(fronts: list) -> list:
    """Where along the front one block (`measure.fronts`) ends and the next begins: at the edge of the one that stands farther
    forward (the other goes on behind it as far as its side wall)."""
    return [fronts[0]["from"], *((a["to"] if a["at"] - b["at"] > 0.5 else b["from"] if b["at"] - a["at"] > 0.5 else (a["to"] + b["from"]) / 2)
                                 for a, b in zip(fronts, fronts[1:])), fronts[-1]["to"]]


def foot_of(fronts: list) -> float:
    """The lowest any of the front walls shows."""
    return min(q["low"] for f in fronts for q in [f, *(q for q in f.get("ahead") or [] if q)])


def plan_of(blocks: list, fronts: list | None, deep: float = 0.0) -> list | None:
    """Each block's front on the ground, in metres that make a storey `STOREY_M` high, from where the 3D measurement has it (`measure.fronts`):
    [{"wide", "eave", "forward": before the widest block's, "deep": back to the building's back (0: not known), "ahead": [{"from",
    "to": shares of its width, "forward", "eave"}]}]; `deep` how deep the measurement has the whole building, where its side shows. None where the fronts
    were not all measured, stand in one line, or do not stand side by side as they were outlined."""
    if not fronts or len(fronts) != len(blocks) or any(f is None for f in fronts):
        return None
    if any(b["from"] < a["from"] or b["to"] < a["to"] or b["from"] < a["to"] - 0.3 * (a["to"] - a["from"]) for a, b in zip(fronts, fronts[1:])):
        return None
    cut, foot, back = cuts(fronts), foot_of(fronts), max(f["at"] for f in fronts) - deep
    main = max(range(len(blocks)), key=lambda k: cut[k + 1] - cut[k])
    total = cut[-1] - cut[0]
    if total <= 0 or fronts[main]["high"] - foot < 0.1 * total:
        return None
    unit = STOREY_M * blocks[main]["storeys"] / (fronts[main]["high"] - foot)
    out = []
    for k, f in enumerate(fronts):
        wide = max(1e-6, cut[k + 1] - cut[k])
        ahead = [None if q is None else {"from": max(0.0, (q["from"] - cut[k]) / wide), "to": min(1.0, (q["to"] - cut[k]) / wide),
                                         "forward": round((q["at"] - f["at"]) * unit, 2), "eave": round((q["high"] - foot) * unit, 2)} for q in f.get("ahead") or []]
        out.append({"wide": round(wide * unit, 2), "eave": round((f["high"] - foot) * unit, 2), "forward": round((f["at"] - fronts[main]["at"]) * unit, 2),
                    "deep": round((f["at"] - back) * unit, 2) if deep and f["at"] > back else 0.0, "ahead": ahead})
    steps = [abs(p["forward"]) for p in out] + [q["forward"] for p in out for q in p["ahead"] if q]
    return out if STEP * total * unit <= max(steps) <= total * unit else None


def openings(bp: dict, boxes: list, fronts: list, spots: list, side: str | None) -> list:
    """Where the photo's openings are on a build whose blocks stand as they were measured in 3D (`plan_of`): for
    each of `boxes` (its "spot" is its number in `spots`, `measure.fronts`) what `lander` gives, on the front wall that stands where
    the opening does, or on the side wall (`side`: the one the photo shows) of the block whose edge it is at; None where none is."""
    mass = {m["id"]: m for m in bp["masses"]}
    cut, foot = cuts(fronts), foot_of(fronts)
    total = cut[-1] - cut[0]
    walls = []                                         # (part, side, plane, from, to, eave)
    for k, f in enumerate(fronts):
        if f"p{k}" not in mass:
            continue
        ahead = next((q for q in f.get("ahead") or [] if q), None) if f"p{k}ahead" in mass else None
        edge = {"left": cut[k], "right": cut[k + 1]}.get(side)
        next_to = k - 1 if side == "left" else k + 1
        behind = fronts[next_to]["at"] if 0 <= next_to < len(fronts) else -1e9
        walls.append((f"p{k}", "south", f["at"], cut[k], cut[k + 1], f["high"]))
        if edge is not None and f["at"] > behind:
            walls.append((f"p{k}", side, edge, behind, f["at"], f["high"]))
        if ahead:
            walls.append((f"p{k}ahead", "south", ahead["at"], ahead["from"], ahead["to"], ahead["high"]))
            if edge is not None:
                walls.append((f"p{k}ahead", side, ahead["from" if side == "left" else "to"], f["at"], ahead["at"], ahead["high"]))
    out = []
    for o in boxes:
        s = spots[o["spot"]] if o.get("spot") is not None and o["spot"] < len(spots) else None
        found = []
        for mid, on, plane, a, c, high in walls if s else []:
            here, along = (s["at"], s["x"]) if on == "south" else (s["x"], s["at"])
            off = abs(here - plane) + max(0.0, a - along, along - c) + (0.5 * total if (s["low"] + s["high"]) / 2 > high + 0.12 * total else 0.0)
            turned = s["deep"] > 2 * s["wide"] if on == "south" else s["wide"] > 2 * s["deep"]
            found.append((off + (0.08 * total if turned else 0.0), mid, on, plane, a, c, high))
        if not found or min(found)[0] > 0.2 * total:
            out.append(None)
            continue
        _, mid, on, plane, a, c, high = min(found)
        m = mass[mid]
        rows = wall_rows(m) / max(1e-6, high - foot)
        if on == "south":
            scale = m["w"] / (c - a)
            t, half = (s["x"] - a) * scale, s["wide"] / 1.6 * scale
        else:                                          # back from its front corner
            scale = mass[mid.replace("ahead", "")]["w"] / (cut[int(mid[1:].replace("ahead", "")) + 1] - cut[int(mid[1:].replace("ahead", ""))])
            t, half = (c - s["at"]) * scale, min(s["deep"] / 1.6 * scale, 0.4 * (s["high"] - s["low"]) * rows)      # (seen at a slant)
            t = m["d"] - t if side == "left" else t
        length = m["w"] if on == "south" else m["d"]
        t0, t1 = max(0.0, t - half), min(float(length), t + half)
        out.append({"mass": m, "side": {"left": "west", "right": "east"}.get(on, on), "t0": t0, "t1": t1, "j0": (s["low"] - foot) * rows,
                    "j1": (s["high"] - foot) * rows, "votes": 9} if t1 > t0 else None)
    return out


def _across(m: dict, k: int, fronts: list) -> tuple:
    """(where part k begins along the front, blocks in a measured metre) on the build."""
    cut = cuts(fronts)
    return cut[k], m["w"] / max(1e-6, cut[k + 1] - cut[k])


def item(bp: dict, i: dict, fronts: list) -> dict | None:
    """Where one of the drawing's outlines lies on the front walls (as `facade.lander` gives it), by its "spot": on the block that
    stands there, or on what stands before it when it is as far forward."""
    s = i.get("spot")
    if not s:
        return None
    mass, cut, foot = {m["id"]: m for m in bp["masses"]}, cuts(fronts), foot_of(fronts)
    k = next((k for k in range(len(fronts)) if cut[k] <= s["x"] <= cut[k + 1]), None)
    if k is None or f"p{k}" not in mass:
        return None
    ahead = next((q for q in fronts[k].get("ahead") or [] if q), None) if f"p{k}ahead" in mass else None
    m, a, unit = mass[f"p{k}"], *_across(mass[f"p{k}"], k, fronts)
    high = fronts[k]["high"]
    if ahead and abs(s["at"] - ahead["at"]) < abs(s["at"] - fronts[k]["at"]) and s["low"] < ahead["high"]:
        m, a, high = mass[f"p{k}ahead"], ahead["from"], ahead["high"]
    t0, t1 = max(0.0, (s["x"] - s["wide"] / 1.6 - a) * unit), min(float(m["w"]), (s["x"] + s["wide"] / 1.6 - a) * unit)
    rows = wall_rows(m) / max(1e-6, high - foot)
    return {"mass": m, "side": "south", "t0": t0, "t1": t1, "j0": max(0.0, (s["low"] - foot) * rows), "j1": (s["high"] - foot) * rows,
            "votes": 9} if t1 > t0 else None


def porch(bp: dict, porches: list, items: list, fronts: list) -> list:
    """The outlined porches that stand well before their wall on posts of their own: [(outline, feature)], each as deep as its
    posts stand forward, under a gable where one is drawn over it."""
    mass, foot, out = {m["id"]: m for m in bp["masses"]}, foot_of(fronts), []
    inside = lambda i, p: p["box"][0] - 0.02 <= (i["box"][0] + i["box"][2]) / 2 <= p["box"][2] + 0.02 \
        and p["box"][1] - 0.05 <= (i["box"][1] + i["box"][3]) / 2 <= p["box"][3]      # noqa: E731
    for p in porches:
        posts = [i["spot"] for i in items if i["kind"] == "post" and i.get("spot") and inside(i, p)]
        if p["what"] == "balcony" or not p["roofed"] or len(posts) < 2:
            continue
        gable = next((i["spot"] for i in items if i["kind"] == "gable" and i.get("spot") and inside(i, p)), None)
        at = sorted(s["at"] for s in posts)[len(posts) // 2]
        a, c = min(s["x"] - s["wide"] / 1.6 for s in posts), max(s["x"] + s["wide"] / 1.6 for s in posts)
        cut = cuts(fronts)
        k = max(range(len(fronts)), key=lambda k: min(c, cut[k + 1]) - max(a, cut[k]))
        m = mass.get(f"p{k}")
        if m is None or m.get("shape", "box") != "box" or at - fronts[k]["at"] < 0.06 * (cut[-1] - cut[0]):
            continue
        x, unit = _across(m, k, fronts)
        u0, u1 = max(0, round((a - x) * unit)), min(m["w"], round((c - x) * unit))
        rows = wall_rows(m) / max(1e-6, fronts[k]["high"] - foot)
        under = max(s["high"] for s in posts)
        if u1 - u0 < 5:
            continue
        thick = 2 if p["held"] == "pillars" and u1 - u0 >= 8 else 1
        n = max(2, min(len(posts), (u1 - u0) // (thick + 3) + 1))
        out.append((p, {"kind": "porch", "mass": m["id"], "side": "south", "u": u0, "w": u1 - u0, "depth": max(3, round((at - fronts[k]["at"]) * unit)),
                        "height": max(4, min(wall_rows(m) - 2, round((under - foot) * rows))), "deck": False, "railing": p["rail"] != "none",
                        "rail": p["rail"], "support": p["held"] if p["held"] not in ("none", "brackets") else "posts", "wrap": False, "thick": thick,
                        "gable": gable is not None, "posts": [u0 + round(q * (u1 - u0 - thick) / (n - 1)) for q in range(n)]}))
    return out


def bay(bp: dict, boxes: list, spots: list, fronts: list) -> list:
    """Bays: two windows or more side by side on one storey, standing out from the block's front they belong to: [(the numbers of
    their boxes, feature)]."""
    mass, foot, cut, out = {m["id"]: m for m in bp["masses"]}, foot_of(fronts), cuts(fronts), []
    total = cut[-1] - cut[0]
    for k, f in enumerate(fronts):
        m = mass.get(f"p{k}")
        if m is None or m.get("shape", "box") != "box":
            continue
        near = [(n, spots[o["spot"]]) for n, o in enumerate(boxes) if o["label"] == "window" and o.get("spot") is not None and spots[o["spot"]]]
        near = [(n, s) for n, s in near if cut[k] < s["x"] < cut[k + 1] and 0.03 * total < s["at"] - f["at"] < 0.2 * total
                and not (s["deep"] > 2 * s["wide"] and any(abs(s["x"] - e) < 0.04 * total for e in cut[k:k + 2]))]
        level = [(n, s) for n, s in near if near and abs(s["low"] - near[0][1]["low"]) < 0.5 * (s["high"] - s["low"])]
        if len(level) < 2:
            continue
        x, unit = _across(m, k, fronts)
        a = min(s["x"] - s["wide"] / 1.6 for _, s in level)
        c = max(s["x"] + s["wide"] / 1.6 for _, s in level)
        u0, u1 = max(0, int((a - x) * unit) - 1), min(m["w"], round((c - x) * unit) + 1)
        rows = wall_rows(m) / max(1e-6, f["high"] - foot)
        low, high = min(s["low"] for _, s in level), max(s["high"] for _, s in level)
        y = max(1, round((low - foot) * rows))
        h = max(2, min(wall_rows(m) - 1 - y, round((high - low) * rows)))
        if u1 - u0 < 5:
            continue
        out.append(([n for n, _ in level], {"kind": "bay", "mass": m["id"], "side": "south", "u": u0, "w": u1 - u0, "y": y, "h": h, "round": True,
                                            "depth": max(1, min((u1 - u0 + 1) // 2, round((max(s["at"] for _, s in level) - f["at"]) * unit)))}))
    return out
