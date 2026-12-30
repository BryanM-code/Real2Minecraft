"""Porches, verandas and balconies where the photo has them, on what holds them up there.

`compose` only knows that a building has a porch or balconies, and draws a typical one. Here the
vision model outlines each (`PORCHES`), with its supports and railing, and `put` builds those on
the walls they cover, in place of the typical ones.
"""
from __future__ import annotations

import numpy as np

from .facade import _rays, lander, on_wall
from .massing import box_of, objects
from .spec import wall_rows

PORCHES = """Look along the front of the main building in this photo for places covered by a roof, a floor or arches held up in front of the wall: a porch or
a small roofed entrance at its doors, a veranda, a balcony on an upper storey, an arcade. Outline each one, from its foot to the top of its roof
or railing. JSON only, numbers without quotes, one a line: a list of {"bbox_2d": [x1, y1, x2, y2],
"what": "porch|entrance|veranda|balcony|arcade", "roofed": true|false, "held_by": "thin posts|square pillars|round columns|arches|brackets|nothing",
"supports": <how many posts, columns or arches stand along its front>, "railing": "none|bars|balusters|solid", "colour": "<colour of what holds
it up>"}. A plain front with none of these: []."""
HELD = {"thin posts": "posts", "square pillars": "pillars", "round columns": "columns", "arches": "arches",
        "brackets": "brackets", "nothing": "none"}
RAILS = {"none": "none", "bars": "fence", "balusters": "fence", "solid": "solid"}
GROUND = ("porch", "entrance", "veranda", "arcade")


def settle(text: str, frame, size) -> list:
    """The porches and balconies of an answer, their boxes as fractions of the building's `frame` (pixels) in
    a photo of `size`."""
    x0, y0, x1, y1 = frame
    w, h, out = max(1, x1 - x0), max(1, y1 - y0), []
    for o in objects(text):
        b = box_of(o.get("bbox_2d"))
        what = str(o.get("what") or "").lower()
        if b is None or what not in (*GROUND, "balcony"):
            continue
        try:
            n = max(0, min(40, int(o.get("supports") or 0)))
        except (TypeError, ValueError):
            n = 0
        out.append({"what": what, "held": HELD.get(str(o.get("held_by")).lower(), "none"), "supports": n,
                    "rail": RAILS.get(str(o.get("railing")).lower(), "fence"), "roofed": o.get("roofed") is not False,
                    "colour": str(o.get("colour") or ""),
                    "box": [(b[0] * size[0] - x0) / w, (b[1] * size[1] - y0) / h, (b[2] * size[0] - x0) / w, (b[3] * size[1] - y0) / h]})
    return out


def _even(n: int, u: int, w: int) -> list:
    """`n` places spread over `w` blocks from `u`, the first and last at the ends; never closer than three blocks."""
    n = max(2, min(n, (w - 1) // 3 + 1)) if w >= 4 else 2
    return sorted({u + round(k * (w - 1) / (n - 1)) for k in range(n)})


def _paint(bp: dict, items: list, trim: str | None) -> None:
    """The supports and railings in the colour most of them have (the widest one's, where as many have
    another), or the trim's."""
    from .materials import TRIMS, match, word_lab
    from .spec import shape_ok
    items = sorted(items, key=lambda i: i["box"][0] - i["box"][2])
    words = [i["colour"] for i in items if word_lab(i["colour"])] or [trim]
    if not word_lab(str(words[0] or "")):
        return
    word = max(words, key=words.count)
    mats = bp["materials"]
    full = [b for b in TRIMS if shape_ok("stairs_top_north", b)]
    if not any(m.get("open") for m in bp["masses"]):      # (an open frame is made of the same block)
        mats["column"] = match(["smooth_quartz", *full], word, None, mats.get("column"))
    mats["railing"] = match([b for b in ("dark_oak_planks", "spruce_planks", "pale_oak_planks", "birch_planks", "oak_planks",
                                         "mangrove_planks", "warped_planks") if shape_ok("fence", b)], word, None, mats.get("railing"))


def _on_span(bp: dict, box: list, spans: list) -> dict | None:
    """Where a box lies on the front wall it covers most of, by the walls' own outlines (as `facade.lander` gives it)."""
    lap = [max(0.0, min(box[2], s[2]) - max(box[0], s[0])) for s in spans]
    k = max(range(len(spans)), key=lambda k: lap[k])
    m = next((m for m in bp["masses"] if m["id"] == f"p{k}"), None)
    if m is None or lap[k] < 0.4 * (box[2] - box[0]):
        return None
    x0, y0, x1, y1 = spans[k]
    t = [(min(max(v, x0), x1) - x0) / (x1 - x0) * m["w"] for v in (box[0], box[2])]
    j = [(y1 - v) / (y1 - y0) * wall_rows(m) for v in (box[3], box[1])]
    return {"mass": m, "side": "south", "t0": t[0], "t1": t[1], "j0": j[0], "j1": j[1], "votes": 9}


def _arches(m: dict, at: dict, supports: int, like: dict) -> list:
    """The arches of an arcade cut in a wall, side by side where it is outlined, as many as stand between its `supports`."""
    u0, u1 = max(1, round(at["t0"])), min(m["w"] - 1, round(at["t1"]))
    n = max(1, min(supports - 1 if supports > 2 else 1, (u1 - u0 + 1) // 4))
    if u1 - u0 < 3:
        return []
    ends = [u0 + round(k * (u1 - u0 + 1) / n) for k in range(n + 1)]
    high = max(3, min(wall_rows(m) - 1 - like["y"], round(at["j1"]) - like["y"]))
    return [dict(like, mass=m["id"], u=a, w=b - a - 1, h=high) for a, b in zip(ends, ends[1:])]


def _portico(bp: dict, m: dict, u0: int, u1: int, supports: int) -> None:
    """A part's portico as wide as it is outlined, where it is outlined; over about all of a gable end, all of it: the
    gable is its pediment."""
    if m["roof"]["type"] == "gable" and m["roof"].get("ridge") == "z" and u1 - u0 >= 0.8 * m["w"]:
        u0, u1 = 0, m["w"]
    if u1 - u0 < 5:
        return
    for k, f in enumerate(bp["features"]):
        # (another porch, off to a side, is not it)
        if f["kind"] == "portico" and f.get("mass") == m["id"] and f.get("side", "south") == "south" \
                and min(u1, f["u"] + f["w"]) - max(u0, f["u"]) >= 0.5 * min(u1 - u0, f["w"]):
            n = supports if supports >= 2 else int(f.get("columns") or 2)
            n = max(2, min(n, (u1 - u0 + 1) // 2))
            bp["features"][k] = dict(f, u=u0, w=u1 - u0, columns=n, thick=f.get("thick", 1) if u1 - u0 >= 4 * n - 2 else 1)


def put(bp: dict, b: dict, items: list, cam: dict, has: dict, spans: list | None = None,
        trim: str | None = None, plan: dict | None = None) -> list:
    """The outlined porches and balconies on a blueprint (changed in place), its typical ones taken off the
    walls they stand on; `b` its build, `has` what the yes-or-no questions say of the photo. A typical
    porch with neither an outline nor a yes goes. `spans`: the front walls of parts p0, p1, ... in the photo's frame,
    when they are outlined: a porch then stands on the wall it is outlined on, whatever the camera says. `plan` ({"fronts", "items"}): where walls and posts were measured in 3D (`plan3d.porch`). Returns what was
    placed, in words."""
    from . import plan3d
    land = lander(bp, b, cam)
    new, notes, used, one = [], [], [], {}
    stood = plan3d.porch(bp, items, plan["items"], plan["fronts"]) if plan else []
    outlined, items = items, [i for i in items if not any(i is p for p, _ in stood)]
    held_by = {tuple(i["box"]): i["supports"] for i in items}
    side_by = lambda a, q: a is not q and a["side"] == q["side"] == "south"      # noqa: E731
    spots = []
    for i in sorted(items, key=lambda i: i["box"][0] - i["box"][2]):
        at = land(i["box"])
        if spans and (at is None or at["side"] == "south"):
            at = _on_span(bp, i["box"], spans) or at
        if at is None or at["votes"] < 3:
            continue
        mine = [(i, at)]
        if i["what"] != "balcony" and at["side"] == "south":      # one porch along several parts' fronts
            ray, m = _rays([i["box"]], b, cam)[0], at["mass"]
            for q in bp["masses"]:
                if q is m or q.get("shape", "box") != "box" or abs(q["z"] + q["d"] - m["z"] - m["d"]) > 4 or q["y"] != m["y"] \
                        or q["x"] < m["x"] + m["w"] and m["x"] < q["x"] + q["w"]:
                    continue
                more = on_wall(ray, q, "south")
                if more and more["t1"] - more["t0"] >= max(4, 0.4 * q["w"]):
                    mine.append((dict(i, supports=max(2, round(i["supports"] * (more["t1"] - more["t0"]) / max(
                        1.0, at["t1"] - at["t0"] + more["t1"] - more["t0"])))), more))
        # (a gable's or a bay's wall just before a wider part's: the porch runs along that part)
        spots += [(k, a) for k, a in mine if not any(q["mass"]["w"] > a["mass"]["w"] and q["mass"]["x"] <= a["mass"]["x"] and
                  a["mass"]["x"] + a["mass"]["w"] <= q["mass"]["x"] + q["mass"]["w"] for _, q in mine if side_by(a, q))]
    typical = [o for o in bp["openings"] if o["kind"] == "arch" and o["side"] == "south" and o["y"] <= 2]
    cut = []                                           # an arcade in the wall itself: its arches where they are outlined
    for i, at in spots:
        m, side = at["mass"], at["side"]
        if typical and side == "south" and i["held"] == "arches" and i["what"] != "balcony" and m.get("shape", "box") == "box":
            cut += _arches(m, at, i["supports"], typical[0])
            used.append(m["id"])
            continue
        if m.get("shape", "box") != "box" or m["roof"]["type"] == "pagoda":
            continue
        length, rows = (m["w"] if side == "south" else m["d"]), wall_rows(m)
        u0, u1 = (round(v) for v in (at["t0"], at["t1"]))
        u0, u1 = (0 if u0 <= 1 else u0), (length if u1 >= length - 1 else u1)
        if u1 - u0 < 3:
            u0 = max(0, min(length - 3, (u0 + u1) // 2 - 1))
            u1 = min(length, u0 + 3)
        floors = sorted(f for f in m["floors"] if f > 2)
        first = floors[0] if floors else rows
        up = i["what"] == "balcony" or at["j0"] > 0.7 * first
        base = {"mass": m["id"], "side": side, "u": u0, "w": u1 - u0, "rail": i["rail"]}
        if any(q["mass"] == m["id"] and q["side"] == side and q["u"] < u1 and u0 < q["u"] + q["w"]
               and (q["kind"] == "balcony") == up and (not up or abs(q["y"] - at["j0"]) < 3) for q in new):
            continue
        if up:
            foot = at["j0"]
            low = foot < 0.4 * first                  # outlined with what holds it up, from the ground
            if low:
                foot = first
            near = min(floors, key=lambda f: abs(f - foot), default=None)
            y = near if near is not None and abs(near - foot) <= 2.5 else round(foot)
            if not 3 <= y <= rows - 2:
                continue
            held = i["held"] if low or i["held"] == "brackets" else "none"
            new.append(dict(base, kind="balcony", y=int(y), depth=2 if u1 - u0 >= 5 or low else 1, support=held,
                            posts=_even(i["supports"] or 2, u0, u1 - u0) if held not in ("none", "brackets") else None))
        else:
            grand = any(f["kind"] == "portico" and f.get("mass") == m["id"] for f in bp["features"])
            r = m.get("recess")
            if grand and side == "south" and i["roofed"] and i["held"] == "columns":
                _portico(bp, m, u0, u1, i["supports"])
            if grand or not i["roofed"] or side == "south" and r and r["u"] < u1 and u0 < r["u"] + r["w"]:
                used.append(m["id"])
                continue
            old = [f for f in bp["features"] if f["kind"] in ("porch", "veranda") and f.get("mass") == m["id"] and f["side"] == side]
            drawn = sorted({p for f in old for p in f.get("posts") or () if u0 <= p < u1})
            levels = round(at["j1"] / max(1, first)) if i["what"] == "veranda" else 1
            depth = 2 if i["what"] == "entrance" or u1 - u0 < 5 else max([3, *(int(f["depth"]) for f in old)])
            n = i["supports"] // max(1, levels) if levels >= 2 and i["supports"] >= 6 else i["supports"]
            posts = drawn if len(drawn) >= 2 and abs(len(drawn) - n) <= 1 else _even(n or 2, u0, u1 - u0)
            held = i["held"] if i["held"] not in ("none", "brackets") else "none"
            if levels >= 2 and len(floors) and i["what"] != "arcade" and held != "none":
                new.append(dict(base, kind="veranda", depth=depth, levels=min(levels, len(floors) + 1), support=held, posts=posts))
            else:
                high = max(3, min(rows - 1, round(at["j1"]) - (depth + 1) // 2, first + 2))
                one.setdefault(tuple(i["box"]), []).append(len(new))
                new.append(dict(base, kind="porch", box=tuple(i["box"]), depth=depth, height=int(high), deck=i["what"] in ("porch", "veranda"),
                                railing=i["rail"] != "none", support=held, posts=posts, wrap=False))
        used.append(m["id"])
        notes.append(f"{i['what']} on {m['id']}'s {side} wall, {i['held']}")
    if cut:
        bp["openings"] = [o for o in bp["openings"] if not (o["side"] == "south" and any(
            a["mass"] == o["mass"] and (o in typical or o["u"] < a["u"] + a["w"] and a["u"] < o["u"] + o["w"]) for a in cut))] + cut
    by_id = {m["id"]: m for m in bp["masses"]}
    for ks in one.values():                            # one porch along several parts has one roof
        level = float(np.median([by_id[new[k]["mass"]]["y"] + new[k]["height"] for k in ks for _ in range(new[k]["w"])]))
        if len(ks) > 1 and all(new[k]["side"] == "south" and new[k].get("support") for k in ks):      # and one row of posts
            at = lambda k: by_id[new[k]["mass"]]["x"] + new[k]["u"]      # noqa: E731
            lo, hi = min(map(at, ks)), max(at(k) + new[k]["w"] for k in ks)
            row = _even(max(2, held_by[tuple(new[ks[0]]["box"])]), lo, hi - lo)
            for k in ks:
                x = by_id[new[k]["mass"]]["x"]
                new[k]["posts"] = [p - x for p in row if at(k) <= p < at(k) + new[k]["w"]] or [new[k]["u"]]
        for k in ks:
            m = by_id[new[k]["mass"]]
            new[k].pop("box", None)
            new[k]["height"] = int(max(3, min(wall_rows(m) - 1, round(level) - m["y"])))
    items = outlined
    new += [f for _, f in stood]
    ground, high = [f for f in new if f["kind"] != "balcony"], [f for f in new if f["kind"] == "balcony"]
    drop = set()
    if ground or has.get("porch") is False and has.get("veranda") is False and not items:
        drop |= {"porch", "veranda"}
    if high or has.get("balconies") is False:
        drop.add("balcony")
    # (a roof the drawing traced without a deck stays, unless a new porch stands there)
    stands = lambda f: any(f.get("mass") == g["mass"] and f.get("side") == g["side"] and f["u"] < g["u"] + g["w"]      # noqa: E731
                           and g["u"] < f["u"] + f["w"] for g in ground)
    bp["features"] = [f for f in bp["features"] if f["kind"] not in drop or f["kind"] == "porch" and not f.get("deck", True)
                      and not stands(f)] + new
    for f in bp["features"]:                          # one said to be there and not outlined: fewer, plainer posts
        if f["kind"] == "porch" and f.get("deck", True) and not f.get("support") and f.get("posts") is None:
            f.update(support="posts" if f["w"] < 9 else "pillars", posts=_even(max(2, round(f["w"] / 6) + 1), f["u"], f["w"]))
    _paint(bp, [i for i in items if i["held"] != "none" or i["what"] == "balcony"] if new else [], trim)
    return notes


def seen(bp: dict, b: dict, cam: dict) -> list:
    """Where a build's porches, porticos, balconies and set-back entries stand in its picture through `cam`: boxes as
    fractions of its frame, to score against the outlined ones."""
    import numpy as np

    from . import camera
    by_id = {m["id"]: m for m in bp["masses"]}
    pos, right, up, n = camera.axes(cam, *camera.frame(b["shape"] > 0))
    u, v, _ = camera.project(camera.surface_points(b["shape"] > 0), (pos, right, up, n))
    u0, v1, du, dv = float(u.min()), float(v.max()), max(1e-6, float(np.ptp(u))), max(1e-6, float(np.ptp(v)))
    found = [(m, "south", r["u"], r["w"], 0, r["h"], 0) for m in bp["masses"] if (r := m.get("recess"))]
    for f in bp["features"]:
        m = by_id.get(f.get("mass"))
        if m is None or f["kind"] not in ("porch", "veranda", "portico", "balcony") or f["side"] == "north":
            continue
        rows = wall_rows(m)
        high = {"porch": lambda: f["height"] + 1, "veranda": lambda: min(rows, f["levels"] * m["storey_h"] + 1),
                "portico": lambda: f["height"] or min(rows, 2 * m["storey_h"]), "balcony": lambda: f["y"] + 2}[f["kind"]]()
        found.append((m, f["side"], f["u"], f["w"], f["y"] if f["kind"] == "balcony" else 0, high, int(f["depth"])))
    out = []
    for m, side, t, w, j0, j1, depth in found:
        a, c = (m["x"] + t, m["x"] + t + w) if side == "south" else (m["z"] + m["d"] - t - w, m["z"] + m["d"] - t) \
            if side == "east" else (m["z"] + t, m["z"] + t + w)
        wall = {"south": m["z"] + m["d"], "east": m["x"] + m["w"], "west": m["x"]}[side]
        off = wall + (-depth if side == "west" else depth)
        at = np.array([(q, m["y"] + j, off) if side == "south" else (off, m["y"] + j, q) for q in (a, c) for j in (j0, j1)], float)
        pu, pv, _ = camera.project(at - np.array(b["origin"], float), (pos, right, up, n))
        out.append([(float(pu.min()) - u0) / du, (v1 - float(pv.max())) / dv, (float(pu.max()) - u0) / du, (v1 - float(pv.min())) / dv])
    return out
