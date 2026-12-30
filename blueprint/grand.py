"""The front of a grand building (a temple front, a great arcade), composed at its own scale.

`ask` puts one question about the entrance front of a classical public building to the vision model: its arches and columns,
the wall and the triangle over them, the figures and the steps before it. `finish` gives the composed build what the front of
such a building has once it is large enough: round columns in proportion to the photo's, an entablature, a pediment that is
the end of the roof behind it, the broad steps it is raised on between side blocks, and what stands on those.
"""
from __future__ import annotations

from .monument import BRICK
from .spec import resolve_materials, shape_ok, wall_rows

STYLES = ("neoclassical", "beaux_arts", "renaissance", "baroque")
KINDS = ("government", "library_museum", "palace", "theatre", "station", "school", "office", "other", "church", "mosque_temple")
TALL = ("skyscraper", "office", "hotel", "apartment")
WHITE = ("calcite", "smooth_quartz", "quartz_block", "quartz_bricks", "polished_diorite", "white_concrete", "bone_block", "mushroom_stem")
GREY = ("stone_bricks", "smooth_stone", "andesite", "polished_andesite", "light_gray_concrete")      # a white stone in shade
CLOSE = 7                    # as many columns stand too close together to show the windows behind them
LEAST_ROWS = 10              # columns shorter than this many blocks stay plain posts
CLASSICAL = 1 / 3             # how steep a temple's gable is
FIGURES = {"lions": "lion", "seated figures": "seated", "standing figures": "standing"}

ASK = """Look at the entrance front in the middle of the main building in this photo and answer what the photo shows.
- arches: how many big round-headed arches stand side by side that lead into the building (0 if none)
- between: the columns on the piers between and beside those arches: "none", "single" (one on each pier) or "paired" (two side by side)
- columns: how many round columns stand free in one row across the front under a beam or a triangle (0 if none, or if they
  stand against piers between arches)
- wall_above: is there another storey of plain or lettered wall over the columns and their beam, in front of any roof
- triangle: where a triangular gable is: "none", "on the columns" or "behind the wall above"
- figures_above: how many stone figures stand high up on the front, over the columns (0 if none)
- beside_steps: what stands on the big stone blocks at both sides of the steps: "none", "lions", "seated figures", "standing figures" or "lamps"
- steps: about how many steps lead up to the entrance (0 if none)
- roof_railing: is there a stone railing along the top of the walls of the wings
- wing_ground: the ground-floor windows of the wings: "arched", "rect" or "none"
- wing_upper: the upper-floor windows of the wings: "arched", "rect" or "none"
- wing_columns: do flat or half-round columns stand between the windows of the wings
Reply with JSON only: {"arches": <int>, "between": "none|single|paired", "columns": <int>, "wall_above": true|false,
 "triangle": "none|on the columns|behind the wall above", "figures_above": <int>, "beside_steps": "none|lions|seated figures|standing figures|lamps",
 "steps": <int>, "roof_railing": true|false, "wing_ground": "arched|rect|none", "wing_upper": "arched|rect|none", "wing_columns": true|false}"""


def asked_of(read: dict) -> bool:
    """Whether a reading is of a building that may have a grand front."""
    form, has = read.get("form") or {}, (read.get("looks") or {}).get("features") or {}
    columns = form.get("portico") if isinstance(form.get("portico"), dict) else {}
    many = str(columns.get("columns") or 0).isdigit() and int(columns.get("columns") or 0) >= 4
    return str(read.get("style")) in STYLES and str(read.get("kind")) in KINDS and bool(
        many or has.get("portico") or has.get("giant_columns") or has.get("arcade") or form.get("arcade"))


def fronted(seen: dict | None) -> bool:
    """Whether the answers are of a front to build as a grand one: great arches with columns between them, or four columns or more."""
    return bool(seen) and (_n(seen.get("columns")) >= 4 or _n(seen.get("arches")) >= 2 and seen.get("between") in ("single", "paired"))


def low(porches: list | None, blocks: list) -> bool:
    """Whether the columns are those of a porch a storey high, outlined well under the eaves, and not a front's."""
    held = [p["box"] for p in porches or [] if p.get("what") == "porch" and p.get("held") in ("columns", "pillars")]
    walls = [b["wall"] for b in blocks if b.get("block") != "tower"] or [b["wall"] for b in blocks]
    if not held or not walls:
        return False
    eave, foot = min(w[1] for w in walls), max(w[3] for w in walls)
    return all(b[1] > foot - 0.6 * (foot - eave) for b in held)


def ask(vlm, photo) -> dict:
    from .describe import ask as question, parse_json
    got = parse_json(question(*vlm, photo, ASK, 400))
    return got if isinstance(got, dict) else {}


def _n(v, most: int = 40) -> int:
    try:
        return max(0, min(most, int(v or 0)))
    except (TypeError, ValueError):
        return 0


def raised(blocks: list, frame, high: float) -> float:
    """How far the main block's front stands over the ground, as a share of its walls' height: the cut-out of a building goes down
    to the foot of its steps. `frame` the cut-out's box and `high` the photo's height in pixels."""
    main = next((b for b in blocks or [] if b.get("block") == "main"), None)
    if main is None or not frame:
        return 0.0
    wall = main["wall"][3] - main["wall"][1]
    return max(0.0, min(0.6, (frame[3] / high - main["wall"][3]) / wall)) if wall > 0 else 0.0


def finish(bp: dict, seen: dict | None, lift: float = 0.0, look: tuple | None = None) -> dict:
    """A composed blueprint with its columned front as a grand one (changed in place) where it is large enough. `look`: the wall's
    colour in the photo (L*a*b*)."""
    meta = bp.get("meta") or {}
    if meta.get("staged"):
        return bp
    if meta.get("style") in STYLES and meta.get("kind") in TALL:
        main = _main(bp)
        if wall_rows(main) >= 10 * int(main["storey_h"]) and main.get("shape", "box") in ("box", "wedge", "bowed"):
            _marble(bp, look)
            _three_parts(bp, main)
        return bp
    if seen is None:
        return bp
    _marble(bp, look)
    _stone(bp)
    main = _main(bp)
    if _n(seen.get("arches")) >= 2 and seen.get("between") in ("single", "paired") and wall_rows(main) >= 2 * LEAST_ROWS \
            and main["w"] >= 10 * _n(seen["arches"]) and main.get("shape", "box") == "box":
        _triumphal(bp, main, seen, lift)
        _sides(bp, main, seen)
        return bp
    for f in bp["features"]:
        if f["kind"] == "portico" and f.get("side", "south") == "south" and not f.get("grand"):
            m = next(m for m in bp["masses"] if m["id"] == f["mass"])
            if _n(f.get("columns")) >= 4 and wall_rows(m) >= LEAST_ROWS + 3 and m.get("shape", "box") == "box":
                _temple(bp, m, f, seen, lift)
                _sides(bp, m, seen)
                break
    return bp


def _three_parts(bp: dict, m: dict) -> None:
    """A tall classical building made like a column: a base, a shaft and a crown with ledges between them, tall arched windows two
    storeys high in the crown, and a deep cornice on brackets under a parapet."""
    mid, sh, rows = m["id"], int(m["storey_h"]), wall_rows(m)
    plinth = m.get("plinth", 0)
    base = max(plinth.values()) if isinstance(plinth, dict) else int(plinth)
    base = max(2 * sh, min(base, rows // 5) // sh * sh) if base >= sh else 3 * sh
    m["plinth"], m["decor"] = 0, [d for d in m.get("decor") or [] if d not in ("pilasters", "cornice")]
    m["roof"].update(type="flat", overhang=0, parapet=0)
    tops = sorted({o["y"] for o in bp["openings"] if o["mass"] == mid and o["kind"] == "window"})
    if len(tops) >= 8:
        low, high = tops[-3], tops[-2]                 # the storey under the last two, and the one it is joined to
        new = []
        for o in bp["openings"]:
            if o["mass"] == mid and o["kind"] == "window" and o["y"] in (low, high):
                if o["y"] == high:
                    continue
                o = dict(o, h=high + o["h"] - low, style="arched", sill=False, mullions=[], shutters=False)
            new.append(o)
        bp["openings"] = new
        under = low - 2
    else:
        under = rows - 3 * sh
    line = lambda y, out, shape, **more: bp["features"].append(      # noqa: E731
        {"kind": "relief", "mass": mid, "side": "all", "w": 0, "y": y, "h": 1, "out": out, "shape": shape, **more})
    for y in (base - 1, base + sh - 1, under - sh, under):
        line(y, 1, "slab_top")
    line(sh - 1, 1, "slab_top")
    line(rows - 4, 1, "full")
    line(rows - 3, 1, "full")
    line(rows - 3, 2, "bracket")
    line(rows - 2, 2, "full")
    line(rows - 2, 3, "bracket")
    line(rows - 1, 3, "full")
    line(rows, 3, "slab_bottom")
    bp["features"].append({"kind": "balustrade", "mass": mid, "side": "all", "y": rows})
    if m.get("shape") == "wedge":                      # the carving over its narrow end
        bp["features"].append({"kind": "statue", "mass": mid, "side": "south", "u": m["w"] // 2 - 1, "o": -2, "y": rows + 1, "base": 1,
                               "figure": "seated", "w": 1})


def _main(bp: dict) -> dict:
    """The mass with the entrance: the one with the front door, else the biggest front."""
    doors = [o["mass"] for o in bp["openings"] if o["kind"] == "door" and o["side"] == "south"]
    return max(bp["masses"], key=lambda m: (m["id"] in doors, m["w"] * wall_rows(m)))


def _marble(bp: dict, look: tuple | None) -> None:
    """A white stone's walls in one block: pure white, or a warm white where the photo shows the stone darker and warm."""
    mats = bp["materials"]
    if mats.get("wall") not in WHITE:
        return
    warm = look is not None and look[0] < 85 and look[2] > 1.5
    mats["wall"] = "mushroom_stem" if warm else "smooth_quartz"
    if mats.get("wall_base") in WHITE + GREY:
        mats["wall_base"] = "smooth_quartz"
    for m in bp["masses"]:
        own = m.get("materials") or {}
        for role in ("wall", "wall_base"):
            if own.get(role) in WHITE + GREY:
                own.pop(role)


def _stone(bp: dict) -> None:
    """The plinth and the steps in the wall's own stone, where it comes in steps."""
    mats = bp["materials"]
    wall = {"quartz_bricks": "smooth_quartz", "chiseled_quartz_block": "smooth_quartz", "cut_sandstone": "smooth_sandstone",
            "white_concrete": "smooth_quartz", "mushroom_stem": "smooth_quartz",
            "bone_block": "smooth_quartz", "light_gray_concrete": "andesite"}.get(mats.get("wall"), mats.get("wall"))
    if wall and wall not in BRICK and not wall.endswith("planks") and all(shape_ok(s, wall) for s in ("stairs_north", "slab_bottom", "stairs_top_north")):
        mats["wall_base"] = mats["column"] = mats["cap"] = wall
        for m in bp["masses"]:
            if m.get("materials"):
                m["materials"].pop("wall_base", None)
    if mats.get("window") in ("glass", "light_blue_stained_glass"):
        mats["window"] = "gray_stained_glass"          # deep windows in thick walls look dark


def _raise(bp: dict, m: dict, by: int) -> None:
    """A mass and what is on it `by` rows higher, on a plinth."""
    m["walls"] += by
    plinth = m.get("plinth", 0)
    m["plinth"] = {s: (plinth.get(s, 0) if isinstance(plinth, dict) else plinth) + by for s in ("south", "north", "east", "west")}
    m["floors"] = sorted({0, *(f + by for f in m["floors"])})
    for o in bp["openings"]:
        if o["mass"] == m["id"]:
            o["y"] += by


def _temple(bp: dict, m: dict, f: dict, seen: dict, lift: float) -> None:
    """A portico as a temple front: columns half as wide as they stand apart, a second row where it is deep, raised on steps."""
    n = _n(f["columns"])
    whole = m["roof"]["type"] == "gable" and m["roof"].get("ridge") == "z" and f["w"] >= 0.75 * m["w"]
    if whole:                                          # the triangle is the end of the main roof
        f.update(u=0, w=m["w"])
    if n % 2 == 0 and f["w"] % 2:                      # the same on both sides of the middle
        f["w"] -= 1
    old = int(f.get("lift", 0))
    want = max(old, round(lift * wall_rows(m)))
    if want > old:
        _raise(bp, m, want - old)
        f["lift"] = want
        if f.get("height"):
            f["height"] += want - old
    if whole or not f.get("height"):
        f["height"] = wall_rows(m) - 1
    if f["height"] - f["lift"] < LEAST_ROWS:
        return
    thick = max(1, min(4, round(0.5 * f["w"] / n)))
    f.update(grand=True, thick=thick, columns=n, pediment=bool(f.get("pediment", True)) or seen.get("triangle") == "on the columns",
             depth=max(2 * thick + 2, min(3 * thick + 3, round(0.35 * m["d"]))))
    if whole:
        slope = float((bp.get("meta") or {}).get("front_slope") or 0.0)
        more = round((slope - CLASSICAL) * m["w"] / 2) if slope > CLASSICAL + 0.08 else 0      # its triangle was outlined with the beam under it
        m["walls"] += more
        m["beam_rows"] = more
        f["height"] += more
        f["pitch"] = CLASSICAL
        m["roof"].update(pitch=CLASSICAL, overhang=1)
    _portal(bp, m, f)
    _steps(bp, m, f, seen)


def _portal(bp: dict, m: dict, f: dict) -> None:
    """The entrance behind the columns: a pair of tall doors in a frame."""
    rows, floor = int(f["height"]) - int(f["lift"]), int(f["lift"]) + 1
    w, h = max(3, round(0.08 * f["w"])), max(4, round(0.36 * rows))
    w += (f["w"] - w) % 2
    u, mats = f["u"] + (f["w"] - w) // 2, resolve_materials(bp["materials"], m.get("materials"))
    shown = _n(f["columns"]) < CLOSE
    bp["openings"] = [o for o in bp["openings"] if o["mass"] != m["id"] or o["side"] != "south" or o["u"] >= f["u"] + f["w"] or o["u"] + o["w"] <= f["u"]
                      or shown and o["kind"] == "window" and (o["u"] > u + w or o["u"] + o["w"] < u or o["y"] > floor + h + 1)]
    bp["openings"] += [{"mass": m["id"], "side": "south", "kind": "panel", "u": u - 1, "y": floor, "w": w + 2, "h": h + 1, "material": mats["trim"]},
                       {"mass": m["id"], "side": "south", "kind": "panel", "u": u, "y": floor, "w": w, "h": h, "material": mats["door"]}]


def _steps(bp: dict, m: dict, f: dict, seen: dict) -> None:
    """The flight up to a raised front, between side blocks with what stands on them."""
    top = int(f["lift"])
    bp["features"] = [q for q in bp["features"] if not (q["kind"] == "steps" and q.get("mass") == m["id"])]
    if top < 1:
        return
    cheek = max(1, min(7, round(0.1 * f["w"]))) if top >= 3 else 0
    tread = 2 if top >= 5 else 1
    flight = {"kind": "steps", "grand": True, "mass": m["id"], "side": "south", "u": f["u"] + cheek, "w": f["w"] - 2 * cheek, "top": top, "rise": top + 1,
              "tread": tread, "out": f["depth"] + 1, "cheek": cheek, "landing": 0}
    bp["features"].append(flight)
    figure = FIGURES.get(str(seen.get("beside_steps")))
    if figure and cheek >= 3:
        wide, large = {"standing": 3, "lion": 3, "seated": 5}[figure], 2 if cheek >= 5 else 1
        wide = wide if large == 2 else 2
        for u in (f["u"] + (cheek - wide) // 2, f["u"] + f["w"] - cheek + (cheek - wide) // 2):
            # (half-way out on the blocks, clear of the columns)
            bp["features"].append({"kind": "statue", "mass": m["id"], "side": "south", "u": u + (large == 2 and figure == "standing"),
                                   "o": max(f["depth"] + 5 + large, f["depth"] + 1 + round(0.5 * tread * (top + 1))),
                                   "y": top + 1, "base": 2, "figure": figure, "size": large, "w": 1})


def _triumphal(bp: dict, m: dict, seen: dict, lift: float) -> None:
    """A front of great arches with columns between them under a beam, and over it a storey of plain wall with figures before it and
    the end of a roof behind."""
    by = max(0, round(lift * wall_rows(m)))
    if by:
        _raise(bp, m, by)
    w, n, H = m["w"], _n(seen["arches"]), wall_rows(m) - by
    above = bool(seen.get("wall_above"))
    span = (0.53, 0.16) if above else (0.7, 0.2)       # how much of the wall the arches and the beam take
    h, beam = round(span[0] * H), max(3, round(span[1] * H))
    paired = seen["between"] == "paired"
    u = round(0.1 * w) if w >= 14 * n else 1
    width = w - 2 * u
    each = max(4, round(width / (n + 0.4) * (0.37 if paired else 0.28)))
    thick = max(1, min(3, (each - 1) // 2 if paired else each - 2))
    front = {("south", m["id"])}
    for q in [q for q in bp["masses"] if str(q["id"]).startswith("x") and m["x"] <= q["x"] and q["x"] + q["w"] <= m["x"] + m["w"]]:
        bp["masses"].remove(q)                         # (a gable read on it is the one behind its wall)
        bp["openings"] = [o for o in bp["openings"] if o["mass"] != q["id"]]
        bp["features"] = [f for f in bp["features"] if f.get("mass") != q["id"]]
    bp["openings"] = [o for o in bp["openings"] if (o["side"], o["mass"]) not in front]
    bp["features"] = [f for f in bp["features"] if not (f.get("mass") == m["id"] and f.get("side", "south") == "south" and f["kind"] in (
        "portico", "porch", "steps", "balcony", "veranda", "sign", "awning", "bay"))]
    m["recess"], m["floors"], m["decor"] = None, [by], [d for d in m.get("decor") or [] if d not in ("pilasters", "cornice")]
    m["roof"] = {"type": "flat", "overhang": 0, "parapet": 1}
    bp["features"].append({"kind": "arcade", "mass": m["id"], "side": "south", "u": u, "w": width, "y": by + 1, "h": h, "depth": max(3, min(6, m["d"] // 4)),
                           "arches": n, "columns": seen["between"], "thick": thick, "beam": beam, "beyond": u})
    top = by + 1 + h + 2 + beam + 1                    # over the beam's ledge
    rows = wall_rows(m)
    out = thick + 1
    if above and rows - top >= 5:
        k = _n(seen.get("figures_above"), 12)
        tall = rows - top
        if k >= 2:                                     # they stand over the columns
            pitch = (width - each) / n
            spots = [u + round(q * pitch) + each / 2 for q in range(n + 1)]
            pairs = k >= 2 * n or paired and k >= n + 2
            for q, c in enumerate(spots):
                for d in ((-2, 2) if pairs and 0 < q < n else (0,)):
                    bp["features"].append({"kind": "statue", "mass": m["id"], "side": "south", "u": round(c + d - 0.5), "o": 1, "y": top, "base": 1,
                                           "figure": "standing", "size": 2 if tall >= 10 else 1, "w": 1})
    for y, o in ((rows - 1, 1), (rows - 2, 1)):
        bp["features"].append({"kind": "relief", "mass": m["id"], "side": "all", "w": 0, "y": y, "h": 1, "out": o, "shape": "slab_top" if y == rows - 1 else "bracket"})
    if seen.get("triangle") == "behind the wall above":
        gw = 2 * round(0.33 * w) + w % 2
        back = max(3, m["d"] // 4)
        bp["masses"].append({"id": "attic", "x": m["x"] + (w - gw) // 2, "z": m["z"], "w": gw, "d": m["d"] - back, "y": m["y"] + rows, "walls": 2, "floors": [0],
                             "storey_h": 4, "plinth": 0, "decor": [], "corner_trim": False, "roof": {"type": "gable", "ridge": "z", "pitch": 0.4, "overhang": 1}})
    base = {"u": 0, "w": w, "lift": by, "depth": out + 1}
    _steps(bp, m, base, seen)


def _sides(bp: dict, main: dict, seen: dict) -> None:
    """The wings of a grand front: the same on both sides, in bays, with a ledge under their roof and the railing on it."""
    top, below = wall_rows(main) - int(main.pop("beam_rows", 0)), (bp.get("meta") or {}).get("below") or {}
    for m in bp["masses"]:                             # as high as they reach beside it in the photo
        if 0 < int(below.get(m["id"], 0)) < top and m.get("shape", "box") == "box" and 0 < top - below[m["id"]] - wall_rows(m) <= 0.6 * wall_rows(m):
            _raise(bp, m, top - below[m["id"]] - wall_rows(m))
    left = [m for m in bp["masses"] if m["x"] + m["w"] <= main["x"] + 2 and m["y"] == main["y"]]
    right = [m for m in bp["masses"] if m["x"] >= main["x"] + main["w"] - 2 and m["y"] == main["y"]]
    for m in left + right:
        rows = wall_rows(m)
        if rows < 9 or m.get("shape", "box") != "box":
            continue
        # (a ledge or the wing's own roof outlined as a porch's, with nothing under it)
        bp["features"] = [f for f in bp["features"] if not (f["kind"] == "porch" and f.get("mass") == m["id"] and not f.get("deck", True) and not f.get("posts"))]
        two = seen.get("wing_ground") in ("arched", "rect") and seen.get("wing_upper") in ("arched", "rect") and rows >= 15
        if two and (seen.get("wing_ground") == "arched" or seen.get("wing_columns")):
            _bays(bp, m, seen)
        if m["roof"]["type"] == "flat":
            if seen.get("roof_railing"):
                m["roof"].update(parapet=0)
                bp["features"].append({"kind": "balustrade", "mass": m["id"], "side": "all", "y": rows})
        bp["features"].append({"kind": "relief", "mass": m["id"], "side": "all", "w": 0, "y": rows - 1, "h": 1, "out": 1, "shape": "slab_top"})
        bp["features"].append({"kind": "relief", "mass": m["id"], "side": "all", "w": 0, "y": rows - 3, "h": 1, "out": 1, "shape": "slab_bottom"})
    if len(left) == 1 and len(right) == 1:             # what a tree hides on one side the other shows
        a, b = left[0], right[0]
        front = lambda m: [o for o in bp["openings"] if o["mass"] == m["id"] and o["side"] == "south"]      # noqa: E731
        if abs(a["w"] - b["w"]) <= 0.12 * max(a["w"], b["w"]) and abs(wall_rows(a) - wall_rows(b)) <= 3 and len(front(a)) != len(front(b)):
            if len(front(a)) > len(front(b)):
                a, b = b, a
            mirrored = [dict(o, mass=a["id"], u=max(0, min(a["w"] - o["w"], b["w"] - o["u"] - o["w"] + round((a["w"] - b["w"]) / 2)))) for o in front(b)]
            bp["openings"] = [o for o in bp["openings"] if not (o["mass"] == a["id"] and o["side"] == "south")] + mirrored


def _bays(bp: dict, m: dict, seen: dict) -> None:
    """A wing's front in bays: a tall window below, a smaller one above, and a flat column between bays where it has them."""
    rows, base = wall_rows(m), 0
    n = max(2, min((m["w"] - 2) // 6, round(m["w"] / 8)))
    pitch = (m["w"] - 2) / n
    lower, upper = round(0.42 * rows), round(0.17 * rows)
    y0, y1 = base + max(2, round(0.12 * rows)), base + round(0.64 * rows)
    bp["openings"] = [o for o in bp["openings"] if not (o["mass"] == m["id"] and o["side"] == "south")]
    for k in range(n):
        c = 1 + (k + 0.5) * pitch
        for y, h, wide, look in ((y0, lower, 3 if pitch < 9 else 5, seen["wing_ground"]), (y1, upper, 3, seen["wing_upper"])):
            bp["openings"].append({"mass": m["id"], "side": "south", "kind": "window", "u": int(round(c - wide / 2)), "y": y, "w": wide, "h": max(2, h),
                                   "style": "arched" if look == "arched" else "rect"})
    if seen.get("wing_columns"):
        for k in range(n + 1):
            u = min(m["w"] - 2, max(0, int(round(1 + k * pitch - 1))))
            bp["features"].append({"kind": "relief", "mass": m["id"], "side": "south", "u": u, "w": 2, "y": y0 - 1, "h": rows - 3 - y0 + 1, "out": 1, "material": "column"})
    bp["features"].append({"kind": "relief", "mass": m["id"], "side": "south", "u": 0, "w": m["w"], "y": y1 - 3, "h": 1, "out": 1, "shape": "slab_top"})
