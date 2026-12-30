"""The drawing of the photo's front (`drawing`) put on a build.

`compose` builds the parts and a typical front; the drawing says what this building's front really
has, and where. Each outline is looked at through the photo's fitted camera (`facade.lander`) and
lands on the wall it covers:

- `add_gables`: front gables the build has none for, on the wall under them;
- `draw_on`, after the windows and doors are placed: patches of other materials (`_walls`), porch
  roofs and posts, an entry tucked under the storey above (`_porches`), shutters on the windows
  that have them, bays only where one is drawn, chimneys and dormers where they stand.

What the drawing does not show stays as compose built it.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .facade import _on_plane, _rays, aligned, lander, on_wall
from .spec import PITCHES, load, material_index, wall_rows

NOT_WALLS = ("dormer", "column", "pillar", "chimney", "railing", "retaining", "balustrade", "porch wall")  # outlined as walls, they stand off the wall
PIPE = 0.55                  # blocks: a chimney drawn thinner than this is a vent pipe
SNAP = 1.6                   # blocks: an edge this near the wall's end or a storey's line is on it


def framed(drawing: dict, frame, size) -> list:
    """The drawing's items with their boxes as fractions of the building's frame (pixels) in a
    photo of `size` (width, height)."""
    x0, y0, x1, y1 = frame
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    return [dict(i, box=[(i["box"][0] * size[0] - x0) / w, (i["box"][1] * size[1] - y0) / h,
                         (i["box"][2] * size[0] - x0) / w, (i["box"][3] * size[1] - y0) / h])
            for i in drawing.get("items") or []]


def _boxes(bp: dict) -> list:
    return [m for m in bp["masses"] if m.get("shape", "box") == "box" and not m.get("open")
            and m["roof"]["type"] != "pagoda" and not m.get("taper")]


def add_gables(bp: dict, items: list, cam: dict) -> tuple:
    """(blueprint, how many were added): a gable over the front wall for each one drawn that no part
    of the build has: as wide as drawn, its ridge running back into the roof behind."""
    from .build import build
    from .compose import _wall_block
    drawn = [i for i in items if i["kind"] == "gable"]
    if not drawn:
        return bp, 0
    bp = load(copy.deepcopy(bp))
    b = build(bp)
    added = 0
    for n, i in enumerate(sorted(drawn, key=lambda i: i["box"][0] - i["box"][2])):
        ray = _rays([i["box"]], b, cam)[0]
        best = None
        for m in _boxes(bp):
            ends = [_on_plane(ray(s, 1.0), m, "south") for s in (0.0, 1.0)]
            tip = _on_plane(ray(0.5, 0.0), m, "south")
            if None in ends or tip is None:
                continue
            t0, t1 = ends[0][0], ends[1][0]
            # over this wall, what is not hidden behind a part at least as far forward
            inside = min(t1, m["w"]) - max(t0, 0.0)
            hidden = sum(max(0.0, min(m["x"] + t1, q["x"] + q["w"]) - max(m["x"] + t0, q["x"])) for q in _boxes(bp)
                         if q is not m and q["z"] + q["d"] >= m["z"] + m["d"]
                         and q["y"] + wall_rows(q) >= m["y"] + wall_rows(m) - 1)
            # its foot is about at the eave
            if m["roof"]["type"] == "flat" and m["roof"].get("battlements"):
                continue
            # small ones along a flat roof are its canopies or a parapet's edge
            if m["roof"]["type"] == "flat" and t1 - t0 < 0.4 * m["w"]:
                continue
            # over a columned entrance: the pediment it has already
            if any(f["kind"] == "portico" and f.get("mass") == m["id"] and f.get("side", "south") == "south"
                   and min(t1, f["u"] + f["w"]) - max(t0, f["u"]) > 0.5 * f["w"] for f in bp["features"]):
                continue
            if inside < 0.35 * (t1 - t0) or inside + hidden < 0.6 * (t1 - t0) or abs(ends[0][1] - wall_rows(m)) > 0.35 * wall_rows(m) + 2:
                continue
            key = (abs(ends[0][1] - wall_rows(m)), -(m["z"] + m["d"]))
            if best is None or key < best[0]:
                best = (key, m, t0, t1, tip[1])
        if best is None:
            continue
        _, m, t0, t1, tip = best
        x0, x1 = m["x"] + t0, m["x"] + t1
        have = [q for q in _boxes(bp) if q["roof"]["type"] in ("gable", "gambrel") and q["roof"]["ridge"] == "z"
                and min(x1, q["x"] + q["w"]) - max(x0, q["x"]) > 0.6 * max(t1 - t0, 1) and q["w"] < 1.8 * (t1 - t0)]
        if have or m["roof"]["type"] not in ("gable", "hip", "shed", "flat") or m["roof"]["ridge"] == "z" and \
                m["roof"]["type"] == "gable":
            continue
        w = int(round(t1 - t0))
        w -= (w + 1) % 2                               # odd: a peak, not a flat top
        over = t0 < -1.5 or t1 > m["w"] + 1.5         # it runs on behind its neighbour
        if w < 5 or w > m["w"] + 1 and not over or m["d"] < 5:
            continue
        rise = max(1.0, tip - wall_rows(m))
        pitch = min((p for p in PITCHES if p <= 2.0), key=lambda p: abs(p - 2.0 * rise / w))
        back = max(0.25, float(m["roof"].get("pitch", 1.0)))
        d = min(m["d"] - 1, max(3, math.ceil(w / 2.0 * pitch / back) + 1))
        x = int(round((x0 + x1) / 2 - w / 2))
        x = x if over else max(m["x"], min(m["x"] + m["w"] - w, x))
        own = dict(m.get("materials") or {})
        if i.get("material"):                          # (a colour alone is mostly its roof's)
            own["wall"] = _wall_block({"material": i.get("material"), "colour": i.get("colour")}, i.get("lab"),
                                      own.get("wall") or bp["materials"].get("wall", "smooth_sandstone"))
        bp["masses"].append({"id": f"g{n}", "x": x, "z": m["z"] + m["d"] - d - (1 if over else 0), "w": w, "d": d,
                             "y": m["y"] + wall_rows(m) - 2,
                             "walls": 2, "floors": [], "plinth": 0, "corner_trim": False, "materials": own,
                             "roof": {"type": "gable", "ridge": "z", "pitch": pitch, "overhang": 1}})
        added += 1
    return load(bp), added


def draw_on(bp: dict, items: list, cam: dict, bays: bool = True, words: dict | None = None, spans: list | None = None,
            counted: tuple = (), fronts: list | None = None) -> tuple:
    """(blueprint, notes): the drawing's walls, porches, shutters, bays, chimneys and dormers on a
    build whose windows and doors are placed. `bays`: whether the reading says the building has bay
    windows (an outline alone is often a plain window); `words`: {mass id: [its wall as each reading
    has it]}, for the shade; `spans`: the front walls as outlined (`facade.aligned`);
    `counted`: the masses whose windows the photo's own pattern gave (`grid`); `fronts`: where the walls stand, for a build
    whose blocks stand as they were measured in 3D (`plan3d`: its porches are built from that)."""
    from . import plan3d
    from .build import build
    bp = load(copy.deepcopy(bp))
    b = build(bp)
    land, move, notes = lander(bp, b, cam), aligned(bp, b, cam, spans), []
    found, gables = [], [i["box"] for i in items if i["kind"] == "gable"]
    for i in items:
        if i["kind"] == "wall" and any(p in str(i.get("part")).lower() for p in NOT_WALLS):
            continue
        if i["kind"] == "porch_roof" and any(_same(i["box"], g) for g in gables):
            continue                                   # one outline called both: the gable
        if fronts and i["kind"] in ("wall", "shutter"):
            at = plan3d.item(bp, i, fronts)
            if at:
                found.append(dict(i, **at))
        elif not fronts and i["kind"] in ("wall", "post", "porch_roof", "shutter", "bay", "dormer"):
            at = land(move(i["box"]) if i["kind"] in ("wall", "shutter") else i["box"])      # (a porch runs past its wall)
            if at and at["side"] == "south":
                found.append(dict(i, **at))
    of = lambda kind: [i for i in found if i["kind"] == kind]      # noqa: E731
    white = max((i["lab"][0] for i in items if i.get("lab") and "white" in str(i.get("colour"))
                 and i["kind"] in ("post", "wall", "shutter")), default=None)
    _walls(bp, of("wall"), words or {}, white, counted)
    _porches(bp, of("porch_roof"), of("post"), any(i["kind"] == "railing" for i in items), notes)
    _shutters(bp, items, of("shutter"))
    if not fronts:
        _bays(bp, of("bay") if bays else [])
    if any(i.get("sure") for i in items):
        if any(f["kind"] in ("chimney", "dormer") for f in bp["features"]):      # (the bare roof: these stand in it)
            bare = build(dict(bp, features=[f for f in bp["features"] if f["kind"] not in ("chimney", "dormer")]))
        else:
            bare = b
        _roof_items(bp, b, cam, items, move, bare)
    else:
        _on_roof(bp, b, cam, items)
    return load(bp), notes


def _same(a, b) -> bool:
    """Whether two boxes are nearly one."""
    both = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda c: (c[2] - c[0]) * (c[3] - c[1])     # noqa: E731
    return both > 0.7 * max(area(a) + area(b) - both, 1e-9)


def _near(v: float, lines, reach: float = SNAP) -> float:
    line = min(lines, key=lambda s: abs(s - v))
    return line if abs(line - v) <= reach else v


def _block(readings: list, item: dict, white: float | None, default: str) -> str:
    """The block for an outlined wall: of those its material comes in, the nearest its colour."""
    from .compose import _wall_block
    from .materials import EARTH, WALLS, nearest, wall_target, word_lab
    material = readings[0].get("material")
    # "brick" for the colour of a brick wall says nothing: its pixels do
    words = [r.get("colour") for r in readings if r.get("colour")
             and not (item.get("lab") and str(r["colour"]).strip().lower() == material)]
    if material in ("glass", "logs") or material not in WALLS:
        return _wall_block(readings[0], item.get("lab"), default)
    if material == "brick" and any("red" in str(w) for w in words):
        words = ["red brick"]
    target = wall_target(words, item.get("lab"), white)
    if target is None:
        return default
    named = word_lab(str(words[0])) if words else None
    return nearest(WALLS[material], target, named is not None and math.hypot(*named[1:]) > 14
                   and not any(e in str(words[0]) for e in EARTH))


def _one(a: dict, b: dict) -> bool:
    """Whether two outlines are one wall, in sun and in shade maybe: one material, called by one colour or
    by two much alike, or the same to the eye."""
    from .edits import _alike
    if a is b:
        return True
    if "patch" in (a.get("part"), b.get("part")):
        return False
    la, lb = a.get("lab"), b.get("lab")
    off = math.hypot(0.4 * (la[0] - lb[0]), la[1] - lb[1], la[2] - lb[2]) if la and lb else math.inf
    if a.get("material") != b.get("material"):         # brick called plaster further along: one of them has no colour
        return off < 6.0 and not (_said(a) and _said(b)) and "glass" not in (a.get("material"), b.get("material"))
    return not (_said(a) and _said(b)) or a.get("colour") == b.get("colour") or off < 9.0 or _alike(
        {k: a.get(k) for k in ("material", "colour")}, {k: b.get(k) for k in ("material", "colour")})


SHADE = 18.0               # a wall darker than this in the photo (L) is in deep shade: no colour shows


def _shaded(i: dict, main: dict) -> bool:
    """Whether an outline is a wall in deep shade next to a much lighter one, of the same material: its colour can't be told."""
    li, lm = i.get("lab"), main.get("lab")
    return bool(li and lm and li[0] < SHADE and lm[0] > li[0] + 25)


def _said(item: dict) -> bool:
    """Whether an outline's label gives its wall a colour: "brick" or "wood siding" for one says nothing."""
    from .drawing import MATERIALS, word_of
    word = str(item.get("colour") or "").strip().lower()
    return bool(word) and word_of(word, MATERIALS) is None


def _walls(bp: dict, drawn: list, words: dict, white: float | None, counted: tuple = ()) -> None:
    """Each front wall painted as drawn: its own block, then the outlines of other materials or
    colours over it, the biggest first, their edges on the wall's ends and storey lines where near;
    the painted wall is given back as panels. A ground floor read as one other material stands
    unless the drawing shows its wall differently."""
    from .materials import block_lab, word_lab
    walls = {}

    def size(i, low=0.0, high=math.inf):
        """Its area between two rows; twice that when a reading has the part's wall of its material."""
        said = any(isinstance(r, dict) and r.get("material") == i.get("material") for r in words.get(i["mass"]["id"]) or [])
        return (i["t1"] - i["t0"]) * max(0.0, min(i["j1"], high) - max(i["j0"], low)) * (2 if said else 1)
    # the biggest wall of the building: another part's own is the same one in other light, or another
    order = _boxes(bp)
    whole = max((i for i in drawn if i.get("material") and any(i["mass"] is m for m in order)), key=size, default=None)
    if whole:
        # its shade from the lightest of its big stretches: the others are in shadow
        lit = [i for i in drawn if i.get("lab") and _one(i, whole) and size(i) >= 0.25 * size(whole)]
        if lit:
            whole["lab"] = max(lit, key=lambda i: i["lab"][0])["lab"]
        order.sort(key=lambda m: m is not whole["mass"])
    for m in order:
        mine = [i for i in drawn if i["mass"] is m and (i.get("material") or i.get("colour"))]
        if not mine:
            continue
        rows, w = wall_rows(m), m["w"]
        wall = (m.get("materials") or {}).get("wall") or bp["materials"].get("wall", "smooth_sandstone")
        low = m.get("lower_wall")
        first = next((f for f in sorted(m["floors"]) if f > 2), rows)
        main = whole if whole and whole["mass"] is m else max(mine, key=lambda i: size(i, first if first < rows else 0, rows))
        read = [r for r in words.get(m["id"]) or [] if isinstance(r, dict) and r.get("material") == main.get("material")]
        own = next((r["lab"] for r in read if r.get("lab")), None)
        if own and main.get("lab") and own[0] > main["lab"][0] and math.dist(own[1:], main["lab"][1:]) < 10:
            main["lab"] = own                          # the part's plain wall, its windows left out
        if read and main.get("lab"):                   # its readings agree on what it is: its shade from its own pixels
            wall = _block([*read, main], main, white, wall)
            if whole and main is not whole and whole["mass"]["id"] in walls and (_one(main, whole) or _shaded(main, whole)):
                wall = walls[whole["mass"]["id"]]
            before = (m.get("materials") or {}).get("wall") or bp["materials"].get("wall")
            m["materials"] = dict(m.get("materials") or {}, wall=wall)
            if main is whole:                          # the parts built of the same, drawn or not
                for q in bp["masses"]:
                    if q is not m and ((q.get("materials") or {}).get("wall") or bp["materials"].get("wall")) == before:
                        q["materials"] = dict(q.get("materials") or {}, wall=wall)
        # (its biggest outline may be of another colour than the wall is said to be, a glazed front's: painted as such)
        said = [lab for lab in (word_lab(str(r.get("colour") or "")) for r in words.get(m["id"]) or [] if isinstance(r, dict)) if lab]
        named = word_lab(str(main.get("colour") or ""))
        other = not read and named and said and min(math.dist(named, lab) for lab in said) > 25
        walls[m["id"]] = wall
        grid = np.full((rows, w), wall, object)
        if low:
            under = [i for i in mine if i["j0"] < 0.6 * low["rows"] and i is not main]
            told = sum(i["t1"] - i["t0"] for i in under)
            if told < 0.5 * w:                         # not drawn there: as read
                grid[:low["rows"]] = low["block"]
        painted = False
        lines = [0, *(f for f in m["floors"] if f > 0), rows]
        for i in sorted(mine, key=lambda i: (i.get("part") == "patch", -(i["t1"] - i["t0"]) * (i["j1"] - i["j0"]))):
            t0, t1 = round(_near(i["t0"], (0, w))), round(_near(i["t1"], (0, w)))
            j0, j1 = round(_near(max(0.0, i["j0"]), lines)), round(_near(min(float(rows), i["j1"]), lines))
            if t1 - t0 < 2 or j1 - j0 < 2 or m["id"] in counted and t1 - t0 < 0.8 * w:
                continue                               # (a counted wall is one pattern from side to side)
            # (a stretch of what the part is said to be, and no colour given: its shade is the light's)
            plain = i.get("part") != "patch" and not _said(i) and any(
                isinstance(r, dict) and r.get("material") == i.get("material") for r in words.get(m["id"]) or [])
            block = wall if plain or i.get("part") != "patch" and _shaded(i, whole or main) or not other and _one(i, main) else walls[whole["mass"]["id"]] if whole and whole["mass"]["id"] in walls \
                and _one(i, whole) else _block([i], i, white, wall)
            if math.dist(block_lab(block), block_lab(wall)) < 9.0:
                block = wall
            grid[j0:j1, t0:t1] = block
            if plain and low and i is not main and j1 <= 1.4 * low["rows"]:      # the ground floor, read as another wall
                near = min((wall, low["block"], _block([i], i, white, wall)),
                           key=lambda q: math.dist(block_lab(q), i["lab"]) if i.get("lab") else q != low["block"])
                grid[j0:min(j1, low["rows"]), t0:t1] = near
            painted = True
        if not painted:
            continue
        # one block all along the ground floor is the part's own lower wall, on its other sides too
        n = next((f for f in m["floors"] if f > 2), 0)
        full = n and len(set(grid[:n].ravel())) == 1 and grid[0, 0] != wall
        if not full and grid[0, 0] != wall:            # or up to where it ends all along the front
            n = next((j for j in range(rows) if (grid[j] != grid[0, 0]).any()), rows)
            full = 3 <= n <= 0.85 * rows
        m["lower_wall"] = {"rows": int(n), "block": str(grid[0, 0])} if full else None
        base = np.full((rows, w), wall, object)
        if full:
            base[:n] = grid[0, 0]
        bp["openings"][:0] = [{"mass": m["id"], "side": "south", "kind": "panel", "u": u, "y": j, "w": pw, "h": ph,
                               "material": block} for u, j, pw, ph, block in _panels(grid, base)]
        if len(set(grid.ravel())) > 1:
            m["plinth"] = dict(m["plinth"], south=0) if (grid[:2] != base[:2]).any() else m["plinth"]


def _panels(grid, base) -> list:
    """(u, row, width, height, block) rectangles that turn `base` into `grid`."""
    todo, out = grid != base, []
    for j in range(grid.shape[0]):
        for t in range(grid.shape[1]):
            if not todo[j, t]:
                continue
            block, t1, j1 = grid[j, t], t, j
            while t1 < grid.shape[1] and todo[j, t1] and grid[j, t1] == block:
                t1 += 1
            while j1 < grid.shape[0] and todo[j1, t:t1].all() and (grid[j1, t:t1] == block).all():
                j1 += 1
            todo[j:j1, t:t1] = False
            out.append((t, j, t1 - t, j1 - j, str(block)))
    return out


def _porches(bp: dict, roofs: list, posts: list, railing: bool, notes: list) -> None:
    """Porch roofs where drawn, on the posts drawn under them; posts under an upper storey with no
    roof of their own hold it up over an entry set back between them. Each takes the place of the
    porch compose drew on that wall."""
    porch = [dict(f) for f in bp["features"] if f["kind"] == "porch" and f["side"] == "south" and f.get("deck", True)]
    drawn_any = bool(roofs or posts)
    placed, kept, grand = set(), set(), {f.get("mass") for f in bp["features"] if f["kind"] in ("portico", "veranda")}
    for m in _boxes(bp):
        if m["id"] in grand or m.get("jetty"):
            continue
        rows, w = wall_rows(m), m["w"]
        first = next((f for f in sorted(m["floors"]) if f > 2), rows)
        cars = [(o["u"], o["u"] + o["w"]) for o in bp["openings"] if o["kind"] == "garage" and o["mass"] == m["id"]
                and o["side"] == "south"]
        mine = [p for p in posts if p["mass"] is m and p["j0"] < 0.35 * first and p["j1"] < 1.25 * first + 1
                and not any(a - 2 <= (p["t0"] + p["t1"]) / 2 <= c + 2 for a, c in cars)]      # a garage door's frame
        over = [r for r in roofs if r["mass"] is m and r["votes"] >= 5 and 2.5 < r["j0"] < rows - 1]
        old = [f for f in bp["features"] if f["kind"] == "porch" and f.get("mass") == m["id"] and f["side"] == "south"]
        at = lambda p: int(min(w - 1, max(0, (p["t0"] + p["t1"]) / 2)))      # noqa: E731
        new = []
        for r in sorted(over, key=lambda r: r["t0"] - r["t1"]):
            u0, u1 = round(_near(r["t0"], (0, w))), round(_near(r["t1"], (0, w)))
            if u1 - u0 < 3 or any(f["u"] < u1 and u0 < f["u"] + f["w"] for f in new):
                continue
            # (a lamp post in the street stands taller than the roof it seems to hold)
            under = sorted({min(u1 - 1, max(u0, at(p))) for p in mine if u0 - 1.5 <= at(p) <= u1 + 0.5
                            and p["j1"] <= r["j0"] + 2})
            if not under and (u1 - u0 < 5 or r["j0"] > 1.6 * first):
                continue
            new.append({"kind": "porch", "mass": m["id"], "side": "south", "u": u0, "w": u1 - u0,
                        "depth": max(2, min(4, round(0.4 * first))) if under else 2, "height": max(3, round(r["j0"])),
                        "deck": False, "railing": bool(railing and under), "posts": under, "wrap": False})
        if not new and len(mine) >= 2:
            doors = [o for o in bp["openings"] if o["kind"] == "door" and o["mass"] == m["id"] and o["side"] == "south"]
            us = sorted({at(p) for p in mine})
            high = first if first < rows else rows - 1     # a single storey: under its own eave
            if m["d"] >= 7 and high >= 3 and (doors or first == rows):
                near = [o for o in doors if us[0] - 6 <= o["u"] <= us[-1] + 6]
                lo, hi = min([us[0], *(o["u"] - 1 for o in near)]), max([us[-1] + 1, *(o["u"] + o["w"] + 1 for o in near)])
                # to the wall's end where little would be left, but not across a garage door
                lo, hi = (0 if lo <= 4 else lo), (w if w - hi <= 4 else hi)
                lo = max([lo, *(c + 1 for a, c in cars if c <= us[0])])
                hi = min([hi, *(a - 1 for a, c in cars if a >= us[-1])])
                if hi - lo < 3:
                    continue
                m["recess"] = {"u": int(lo), "w": int(hi - lo), "d": 2, "h": int(high), "posts": [int(u) for u in us]}
                placed.add(m["id"])
                notes.append(f"{m['id']}: its entry stands back under the storey above, on {len(us)} posts")
                bp["features"] = [f for f in bp["features"] if f not in old]
            elif old:
                for f in old:
                    f["posts"] = [u for u in us if f["u"] <= u < f["u"] + f["w"]] or None
                    f["railing"] = railing
        if porch and drawn_any and sum(len(f["posts"]) for f in new) < 2:
            # a porch the building is said to have, its posts drawn elsewhere or missed: it keeps them,
            # and is as wide as its roof is drawn
            wide = max((f for f in new if f["height"] <= 1.6 * first), key=lambda f: f["w"], default=None)
            if old and wide and wide["w"] >= 0.5 * old[0]["w"]:
                new = [dict(old[0], u=wide["u"], w=wide["w"])]
            elif not old and wide and wide["w"] >= 8:
                new = [dict(porch[0], mass=m["id"], u=wide["u"], w=wide["w"], height=min(wide["height"], first))]
            elif old and wide and not any(r["box"][2] - r["box"][0] >= 0.45 for r in roofs):
                # only a small roof over the entrance is drawn: that is the porch
                new = [dict(old[0], u=wide["u"], w=wide["w"], height=min(wide["height"], first))]
            else:
                new = []
            kept.update({m["id"]} if new or old else ())
        if new:
            bp["features"] = [f for f in bp["features"] if f not in old] + new
            placed.update({m["id"]} if any(len(f.get("posts") or ()) > 1 for f in new) else ())
    if placed:                                         # the porch is where it is drawn, not where compose guessed
        bp["features"] = [f for f in bp["features"] if f["kind"] != "porch" or f.get("mass") in placed | kept or not f.get("deck")]


def _shutters(bp: dict, items: list, drawn: list) -> None:
    """Shutters on the front windows drawn with them, and on no others, in the colour drawn."""
    from .materials import SHUTTERS, match
    if not any(i["kind"] == "shutter" for i in items):
        return
    before = [(o, o.get("shutters")) for o in bp["openings"] if o["kind"] == "window" and o["side"] == "south"]
    for o in bp["openings"]:
        if o["kind"] != "window" or o["side"] != "south":
            continue
        o["shutters"] = o.get("style", "rect") != "lancet" and any(
            s["mass"]["id"] == o["mass"] and s["j0"] < o["y"] + o["h"] and o["y"] < s["j1"]
            and min(abs(s["t1"] - o["u"]), abs(s["t0"] - (o["u"] + o["w"]))) < 2.5 for s in drawn)
    # most of the front's windows have them: so has one as narrow whose own were missed
    front = [o for o in bp["openings"] if o["kind"] == "window" and o["side"] == "south"]
    those = [o for o in front if o["shutters"]]
    had_them = sum(bool(had) for _, had in before)
    if not those or len(those) < 0.25 * len(front) and had_them >= 0.6 * len(front):
        # drawn beside few of the windows, and said to be on most: as read
        for o, had in before:
            o["shutters"] = had
        those = [o for o in front if o["shutters"]]
    if those and len(those) >= 0.6 * len(front):
        for o in front:
            o["shutters"] = o["shutters"] or o["w"] <= max(t["w"] for t in those) and o.get("style", "rect") != "lancet"
    # two close together are one wide window with a post: shutters on its outer sides
    front.sort(key=lambda o: o["u"])
    for a in front:
        for c in front:
            if a["mass"] == c["mass"] and a["shutters"] and c["shutters"] and 0 <= c["u"] - a["u"] - a["w"] <= 2 \
                    and a["y"] < c["y"] + c["h"] and c["y"] < a["y"] + a["h"]:
                a["shutters"] = "left" if a["shutters"] in (True, "left") else False
                c["shutters"] = "right"
    seen = [i for i in drawn if i.get("colour") or i.get("lab")]
    if seen:
        words = [i["colour"] for i in seen if i.get("colour")]
        labs = [i["lab"] for i in seen if i.get("lab")]
        word, lab = max(words, key=words.count) if words else None, np.median(np.array(labs), 0) if labs else None
        if lab is not None and (word is None and lab[0] < 32 and math.hypot(*lab[1:]) < 16 or lab[0] < 27):
            word = "black"                             # dark ones look bluish under the sky
        bp["materials"]["shutter"] = match(SHUTTERS, word, None if lab is None or word == "black" else tuple(lab))


def _bays(bp: dict, drawn: list) -> None:
    """Bay windows only where one is drawn round a wide window, never over a door."""
    if any(f["kind"] == "bay" for f in bp["features"]):
        bp["features"] = [f for f in bp["features"] if f["kind"] != "bay" or f.get("side") != "south"]
    for i in drawn:
        m = i["mass"]
        window = [o for o in bp["openings"] if o["kind"] == "window" and o["mass"] == m["id"] and o["side"] == "south"
                  and o["u"] < i["t1"] and i["t0"] < o["u"] + o["w"] and o["y"] < i["j1"] and i["j0"] < o["y"] + o["h"]]
        # a bay is one wide window or a group: a plain window called one is not
        if i["t1"] - i["t0"] < 5 or sum(o["w"] for o in window) < 4:
            continue
        u0, u1 = max(0, min(o["u"] for o in window) - 1), min(m["w"], max(o["u"] + o["w"] for o in window) + 1)
        y, h = min(o["y"] for o in window), max(o["h"] for o in window)
        clash = any(o["kind"] in ("door", "garage") and o["mass"] == m["id"] and o["side"] == "south" and o["u"] < u1
                    and u0 < o["u"] + o["w"] for o in bp["openings"])
        if clash or any(f["kind"] == "bay" and f["mass"] == m["id"] and f["u"] < u1 and u0 < f["u"] + f["w"]
                        for f in bp["features"]):
            continue
        bp["features"].append({"kind": "bay", "mass": m["id"], "side": "south", "u": int(u0), "w": int(u1 - u0), "y": int(y),
                               "h": int(h), "depth": 1})


def _roof_height(b: dict, m: dict, x: int, back: int) -> int:
    """The first row above a part's roof, over column `x`, `back` blocks behind its front wall."""
    from .build import LABELS
    x0, y0, z0 = b["origin"]
    col = b["labels"][int(np.clip(x - x0, 0, b["dims"][0] - 1)), :, int(np.clip(m["z"] + m["d"] - 1 - back - z0, 0, b["dims"][2] - 1))]
    rows = np.nonzero(np.isin(col, [LABELS.index(k) for k in ("roof", "wall", "base", "trim")]))[0]
    return int(rows[-1]) + 1 + y0 if len(rows) else m["y"] + wall_rows(m) + 1


def _roof_items(bp: dict, b: dict, cam: dict, items: list, move, bare: dict) -> None:
    """The chimneys and dormers looked at close up (`arbiter.rooftop`), instead of compose's: each on the part it stands
    on, at its place along that part's front; a chimney at the ridge, as high as drawn, a dormer on a slope that faces
    the front. `bare`: the build without any."""
    masses = [m for m in _boxes(bp) if m["w"] >= 5]

    def spot(i, back, ok):
        """(part, x of the outline's left and right, its top row) of the part an outline stands on, by its foot."""
        best = None
        for m in masses:
            if not ok(m):
                continue
            ray = _rays([move(i["box"])], b, cam)[0]
            at = [_on_plane(ray(s, t), dict(m, d=m["d"] - back(m)), "south") for s, t in ((0.0, 0.8), (1.0, 0.8), (0.5, 0.0))]
            if None in at:
                continue
            mid = (at[0][0] + at[1][0]) / 2
            out = max(0.0, 0.5 - mid, mid - m["w"] + 0.5)
            foot = abs(_on_plane(ray(0.5, 1.0), dict(m, d=m["d"] - back(m)), "south")[1] - wall_rows(m))
            if out <= max(2.5, 0.2 * m["w"]) and (best is None or (out, foot) < best[0]):
                best = (out, foot), m, m["x"] + at[0][0], m["x"] + at[1][0], m["y"] + at[2][1]
        return best and best[1:]
    for kind in ("chimney", "dormer"):
        drawn = sorted((i for i in items if i["kind"] == kind), key=lambda i: i["box"][0])
        if not drawn:
            continue
        new, thin = [], []
        for i in drawn:
            if kind == "chimney":
                at = spot(i, lambda m: m["d"] // 2, lambda m: True)
                if at is None:
                    continue
                m, x0, x1, top = at
                if x1 - x0 < PIPE:
                    thin.append(i)
                    continue
                w = 3 if x1 - x0 >= 3.5 and m["w"] >= 12 else 2
                x = max(m["x"], min(m["x"] + m["w"] - w, int(round((x0 + x1 - w) / 2))))
                z = m["z"] + m["d"] // 2 - 1
                roof = max(_roof_height(bare, m, x + k, m["d"] // 2) for k in range(w))
                if not any(abs(f["x"] - x) <= w and abs(f["z"] - z) <= 2 for f in new):
                    new.append({"kind": "chimney", "x": x, "z": z, "w": w, "d": 2, "top": roof + int(np.clip(round(top - roof), 2, 6))})
                continue
            at = spot(i, lambda m: 2, lambda m: m["roof"]["type"] in ("gable", "hip", "mansard", "gambrel", "cross_gable")
                      and m["roof"].get("ridge", "x") == "x")
            if at is None:
                continue
            m, x0, x1, _ = at
            w = 3 if x1 - x0 >= 6 and m["w"] >= 14 else 2
            u = max(1, min(m["w"] - w - 1, int(round((x0 + x1 - w) / 2 - m["x"]))))
            if not any(f["mass"] == m["id"] and u < f["u"] + f["w"] + 2 for f in new):
                new.append({"kind": "dormer", "mass": m["id"], "side": "south", "u": u, "w": w, "h": 2})
        if new or thin:
            bp["features"] = [f for f in bp["features"] if f["kind"] != kind] + new


def _on_roof(bp: dict, b: dict, cam: dict, items: list) -> None:
    """The chimneys and dormers where the drawing has them, as many as drawn; compose's own where it has none."""
    masses = _boxes(bp)
    if not masses:
        return

    def across(i, m, back):
        """x where the middle of an outline lies on a plane `back` blocks behind a mass's front."""
        p = _on_plane(_rays([i["box"]], b, cam)[0](0.5, 0.8), dict(m, d=m["d"] - back), "south")
        return None if p is None else m["x"] + p[0]
    chimneys = [f for f in bp["features"] if f["kind"] == "chimney"]
    drawn = [i for i in items if i["kind"] == "chimney"]
    if chimneys and drawn and len({(f["z"], f["top"]) for f in chimneys}) == 1:
        base = chimneys[0]
        home = next((m for m in masses if m["x"] - 1 <= base["x"] <= m["x"] + m["w"] and m["z"] <= base["z"] < m["z"] + m["d"]),
                    None)
        xs = [across(i, home, home["d"] // 2) for i in drawn] if home else []
        xs = sorted({int(round(x - base["w"] / 2)) for x in xs if x is not None and home["x"] - 2 <= x <= home["x"] + home["w"] + 2})
        if xs:
            keep = [f for f in bp["features"] if f["kind"] != "chimney"]
            for x in xs:
                x = max(home["x"], min(home["x"] + home["w"] - base["w"], x))
                if not any(f["kind"] == "chimney" and abs(f["x"] - x) <= base["w"] for f in keep):
                    keep.append(dict(base, x=x))
            bp["features"] = keep
    dormers = [f for f in bp["features"] if f["kind"] == "dormer"]
    drawn = [i for i in items if i["kind"] == "dormer"]
    if dormers and drawn:
        m = next((m for m in masses if m["id"] == dormers[0]["mass"]), None)
        xs = sorted(x - m["x"] for x in (across(i, m, 2) for i in drawn) if x is not None and 1 < x - m["x"] < m["w"] - 1) if m else []
        w, us = dormers[0]["w"], []
        for x in xs:
            u = max(1, min(m["w"] - w - 1, int(round(x - w / 2))))
            if not us or u >= us[-1] + w + 2:
                us.append(u)
        if us:
            bp["features"] = [f for f in bp["features"] if f["kind"] != "dormer"] + [dict(dormers[0], u=u) for u in us]


GROUND_KINDS = ("drive", "path", "hedge", "bush", "bed", "fence", "garden_wall", "lawn", "tree")
APRON, BESIDE = 9, 6         # blocks of ground in front of the building, and beside and behind it


def _paving(colour: str, path: bool) -> str:
    """The block for a drive or a path of a colour."""
    from .materials import nearest, word_lab
    lab = word_lab(colour or "")
    if lab is None:
        return "smooth_stone" if path else "light_gray_concrete"
    return nearest(("smooth_stone", "light_gray_concrete", "gray_concrete", "bricks", "packed_mud", "smooth_sandstone",
                    "gravel", "coarse_dirt"), lab)


def ground(bp: dict, items: list, cam: dict) -> dict:
    """The blueprint with the ground the drawing shows round the building as its `site`: grass (or
    paving where no lawn or planting shows), a drive to the garage doors, a path to the entrance,
    hedges, bushes and beds along the front, fences and garden walls beside it, trees clear of
    it. Positions across the front are the photo's; nothing stands before a door."""
    from .build import build
    from .camera import frame
    shown = [i for i in items if i["kind"] in GROUND_KINDS]
    if not shown or bp.get("site", {}).get("ground"):
        return bp
    bp = load(copy.deepcopy(bp))
    b = build(bp)
    ms = bp["masses"]
    x0, x1 = min(m["x"] for m in ms), max(m["x"] + m["w"] for m in ms) - 1
    z0, front = min(m["z"] for m in ms), max(m["z"] + m["d"] for m in ms)       # the first column before the front
    top = min(m["y"] for m in ms) - 1
    foremost = dict(id="", x=x0, z=z0, w=x1 - x0 + 1, d=front - z0, y=top + 1)
    by_id = {m["id"]: m for m in ms}
    kinds = {i["kind"] for i in shown}

    def span(i):
        """(first, last) column of an outline on the front's plane."""
        ray = _rays([i["box"]], b, cam)[0]
        a, c = (_on_plane(ray(s, 0.8), foremost, "south") for s in (0.0, 1.0))
        return None if a is None or c is None else (x0 + a[0], x0 + c[0])

    def wall_z(x):
        """The first free column before the building at x."""
        at = [m["z"] + m["d"] for m in ms if m["x"] <= x < m["x"] + m["w"]]
        ahead = [f["depth"] + 1 for f in bp["features"] if f["kind"] in ("porch", "portico", "deck", "veranda", "steps", "bay")
                 and f.get("side") == "south" and f.get("mass") in by_id
                 and by_id[f["mass"]]["x"] + f.get("u", 0) - 1 <= x <= by_id[f["mass"]]["x"] + f.get("u", 0) + f.get("w", 1)
                 and isinstance(f.get("depth"), int)]
        return max(at, default=front) + max(ahead, default=0)
    # the ground ends well before the camera
    apron = max(3, min(APRON, int(0.35 * (cam["dist"] * frame(b["shape"] > 0)[0] - (front - z0) / 2))))
    green = bool(kinds & {"lawn", "hedge", "bush", "bed"})
    site = {"ground": [{"x0": x0 - BESIDE, "x1": x1 + BESIDE, "z0": z0 - BESIDE, "z1": front + apron, "top": top,
                        "material": "grass_block" if green else "smooth_stone", "under": "dirt", "depth": 1}],
            "boxes": [], "bushes": [], "trees": [], "seed": 0}
    clear = set()                                      # columns kept free of planting

    def pave(a, c, z, colour, path):
        a, c = max(x0 - BESIDE, int(a)), min(x1 + BESIDE, int(c))
        if c < a:
            return
        site["ground"].append({"x0": a, "x1": c, "z0": int(z), "z1": front + apron, "top": top, "under": "dirt", "depth": 1,
                               "material": _paving(colour, path)})
        clear.update(range(a, c + 1))
    doors = [(by_id[o["mass"]]["x"] + o["u"], o["w"], o["kind"], by_id[o["mass"]]) for o in bp["openings"]
             if o["kind"] in ("door", "garage") and o["side"] == "south"]
    drive = next((i for i in shown if i["kind"] == "drive"), None)
    garages = [d for d in doors if d[2] == "garage"]
    if drive and garages:
        a, c = min(d[0] for d in garages) - 1, max(d[0] + d[1] for d in garages)
        pave(a, c, min(d[3]["z"] + d[3]["d"] for d in garages), drive.get("colour"), False)
    elif drive and green:
        at = span(drive)
        if at and (at[1] < x0 or at[0] > x1):          # beside the building
            pave(max(at[0], at[1] - 7), min(at[1], max(at[0], at[1] - 7) + 6), front - 4, drive.get("colour"), False)
    path = next((i for i in shown if i["kind"] == "path"), None)
    for x, w, kind, m in doors:
        if kind == "door":
            clear.update(range(x - 1, x + w + 1))
            if green and (path or drive):
                pave(x, x + max(1, w - 1), m["z"] + m["d"], (path or {}).get("colour"), True)
    planted = set()
    for i in sorted(shown, key=lambda i: ("bush", "hedge", "bed").index(i["kind"]) if i["kind"] in ("bush", "hedge", "bed") else 3):
        at = span(i)
        if at is None:
            continue
        a, c = int(round(at[0])), int(round(at[1]))
        if i["kind"] == "bush" and x0 - BESIDE < (a + c) // 2 < x1 + BESIDE:
            x, r = (a + c) // 2, 1 if c - a < 6 else 2
            cols = set(range(x - r, x + r + 1))
            if cols & clear or cols & planted:
                continue
            planted |= cols
            site["bushes"].append({"x": x, "z": max(wall_z(q) for q in cols) + r, "r": r, "material": "azalea_leaves",
                                   "flowers": any(w in str(i.get("colour")) for w in ("pink", "red", "white", "purple", "yellow"))})
        elif i["kind"] in ("hedge", "bed") and green:
            for x in range(max(a, x0 - BESIDE), min(c, x1 + BESIDE) + 1):
                if x in clear or x in planted or x0 - 1 > x or x > x1 + 1:
                    continue
                planted.add(x)
                leaf = "azalea_leaves" if i["kind"] == "hedge" else ("moss_block", "flowering_azalea_leaves", "azalea_leaves")[x % 3]
                z = wall_z(x)
                rise = 0 if leaf == "moss_block" else 1
                site["boxes"].append({"x0": x, "x1": x, "y0": top + rise, "y1": top + rise, "z0": z, "z1": z, "material": leaf})
        elif i["kind"] in ("fence", "garden_wall"):
            wood = i["kind"] == "fence"
            pale = "white" in str(i.get("colour"))
            block = ("pale_oak_planks" if pale else "spruce_planks") if wood else "bricks" if "red" in str(i.get("colour")) \
                else "stone_bricks"
            # what runs across the building stands at the ground's front edge, what is beside it in line with its front
            sides = [(max(a, x0 - BESIDE), x0 - 1, front - 3), (x1 + 1, min(c, x1 + BESIDE), front - 3)]
            if a < x0 + 2 and c > x1 - 2 and i["box"][3] > 1.0:
                sides = [(x0 - BESIDE, x1 + BESIDE, front + apron)]
            for lo, hi, z in sides:
                for x in range(lo, hi + 1):
                    if x not in clear and hi - lo >= 1:
                        site["boxes"].append({"x0": x, "x1": x, "y0": top + 1, "y1": top + (2 if wood else 1), "z0": z, "z1": z,
                                              "material": block, "shape": "fence" if wood else "full"})
        elif i["kind"] == "tree" and len(site["trees"]) < 3:
            x = (a + c) // 2
            x = min(x, x0 - 5) if x < (x0 + x1) / 2 else max(x, x1 + 5)
            x = max(x0 - BESIDE, min(x1 + BESIDE, x))
            if x in clear or any(abs(t["x"] - x) < 6 for t in site["trees"]):
                continue
            site["trees"].append({"x": x, "z": (z0 + front) // 2, "h": 7, "kind": "oak"})
    bp["site"] = site
    return load(bp)
