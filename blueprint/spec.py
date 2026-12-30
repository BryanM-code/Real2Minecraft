"""The blueprint format (`blueprint-1`): a building described by its parts, the description
the photo chain fills in and `blueprint.build` turns into blocks.

Frame: x east (to the right seen from the front), y up, z south (towards the viewer); the
front is the south side. Units are blocks. A blueprint is plain JSON:

    {"format": "blueprint-1",
     "materials": {"wall": "birch_planks", "roof": "stone_bricks", ...},   # role -> block
     "masses": [{"id": "main", "x": 0, "z": 0, "w": 17, "d": 20, "y": 0,
                 "storeys": 2, "storey_h": 5, "plinth": 1,
                 "roof": {"type": "gable", "ridge": "x", "pitch": 0.5, "overhang": 1}}],
     "openings": [{"mass": "main", "side": "south", "kind": "window",
                   "u": 2, "y": 2, "w": 3, "h": 3, "mullions": [1]}],
     "features": [{"kind": "chimney", "x": 1, "z": 11, "w": 3, "d": 3, "top": 19}],
     "site": {"ground": [...], "boxes": [...], "bushes": [...], "trees": [...]}}

A mass is a box of walls: footprint `x`, `z` (its north-west corner), `w` (along x) by `d`
(along z), base row `y` (its ground floor), walls `storeys` x `storey_h` rows high (or
`walls` rows), floor plates at `floors` (row offsets; default every storey). `plinth` rows
at the bottom are the base material (a number, or one per side); `lower_wall` {"rows",
"block"} makes the wall below a row another block (a brick ground floor under siding). An
`open` mass has posts instead of walls, every `bay` blocks, and with `rail` a railing between
them on every floor. `shape` rounds it off (`SHAPES`; a `bowed` one's front curves out, its
corners `bow` blocks behind its middle; a `wedge` runs from its full width at the back to
`prow` blocks at its front; a `tripod` has three round-ended wings, `arm` wide, that end at the
heights its `setbacks` list), `taper` leans its walls in by that many blocks (with `slope` as a
steep roof of stairs), and
`jetty` steps its upper storeys out, and `recess` sets part of its ground floor's front back
under the storey above, on posts. Its roof starts on the row above the walls: `ROOF_TYPES`,
with `clip` (a gable's ends hipped over its top rows), `deck` (a hip cut flat below its peak),
`rail` (a railing round a flat roof or a cut top) and `profile` (a dome's: round, onion, pointed).

An opening sits on one wall of a mass: `u` counts blocks from the wall's left end as seen
from outside, `y` rows above the mass's base row, `w` x `h` the clear opening (a door is
2 high; with a bigger `h` its own colour goes on above it, glass at the top). An opening's
`frame` goes all round it, or "top": a lintel only. A window's `shutters` stand on both sides,
or on its "left" or "right"; under a pitched roof it (or a panel) may rise into the gable. A
garage door's `lights` are a row of panes near its top. Kinds: window, door, garage (recessed
one block), arch, round (a rose window), panel (a patch of another material, e.g. brick round
an entrance). Features (`FEATURE_KINDS`, defaults in `FEATURE_DEFAULTS`): the wall ones
(`WALL_FEATURES`) take a `side`, `u` and `w`; a clock a `side`; a turret a `corner`.
A porch, a veranda and a balcony stand on `support` (posts, pillars, columns, arches, brackets or
none; left out: thin posts under a porch, nothing under a balcony) at the `posts` they list (blocks
from the wall's left end), behind a `rail` (fence, solid or none); a porch's roof may be a `gable`, on
posts `thick` blocks across, and a bay `round`.

Classical and ornamented buildings have parts of their own (`monument`): a `grand` portico (round
columns in proportion, a beam and a pediment), an `arcade` of great arches, `grand` steps between side
blocks, a `statue` (standing, seated or a lion), a `grand` clock, and what runs along or round a wall
(side "all": all four): a `relief` (a band, a ledge, brackets, ribs), a `balustrade`, `pinnacles` and
`lucarnes` (small windows standing out of a steep roof).

Block names drop the "minecraft:" prefix; every role must be a block the vocabulary
(mcvox-v3, 1.21.11) has in the shapes the role needs.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .minecraft import vocab as V

FORMAT = "blueprint-1"
FORMATS = ("blueprint-0", "blueprint-1")          # blueprint-0: an earlier subset that still loads
SIDES = ("south", "north", "east", "west")
ROOF_TYPES = ("gable", "hip", "shed", "flat", "pyramid", "cross_gable", "mansard", "gambrel", "sawtooth",
              "spire", "cone", "dome", "pagoda", "barrel", "butterfly")
DOME_PROFILES = ("round", "onion", "pointed")
LOW_PITCHES = (1 / 3, 0.4)     # a classical gable's, between two of the others
PITCHES = (0.25, 0.5, 0.75, 1.0, 2.0, 3.0)  # rise per block of run: 14, 27, 37, 45, 63, 72 degrees
SHAPES = ("box", "round", "octagon", "bowed", "wedge", "tripod")     # bowed: a box whose front curves out; tripod: three wings
DECOR = ("half_timber", "quoins", "bands", "pilasters", "buttresses", "curtain", "vigas", "cornice", "floor_lines")
WINDOW_STYLES = ("rect", "arched", "lancet")
OPENING_KINDS = ("window", "door", "garage", "panel", "arch", "round")
FEATURE_KINDS = ("chimney", "skylight", "portico", "porch", "balcony", "dormer", "bay", "dome", "stack", "canopy",
                 "awning", "sails", "gallery", "lantern", "finial", "deck", "veranda", "steps", "clock", "turret",
                 "tank", "fire_escape", "marquee", "bell_gable", "sign", "arcade", "statue", "relief", "pinnacles", "lucarnes",
                 "balustrade")
TURRET_CORNERS = ("front_left", "front_right", "back_left", "back_right")
# stepped: crow-stepped gable walls rising above the roof; curved: a bell-shaped edge
GABLE_ENDS = ("plain", "stepped", "curved")
# features attached to one wall of a mass: (mass, side, u along it, w wide)
WALL_FEATURES = ("portico", "porch", "balcony", "bay", "awning", "deck", "veranda", "steps", "fire_escape", "marquee",
                 "sign", "arcade", "statue")
ALL_ROUND = ("relief", "clock", "balustrade", "lucarnes")                # on one wall, or with side "all" on all four
FIGURES = ("standing", "seated", "lion")

# role -> (default block, shapes the builder may draw it in)
ROLES = {
    "wall": ("birch_planks", ("full",)),
    "wall_base": ("stone_bricks", ("full",)),
    "trim": ("spruce_planks", ("full",)),
    "roof": ("deepslate_tiles", ("full", "slab_bottom", "slab_top")),           # stairs where it has them
    "roof_edge": (None, ("full", "slab_bottom", "slab_top")),                   # None: the roof's
    "window": ("glass", ("full",)),                    # panes where it has them
    "frame": (None, ("full",)),                                                  # None: trim
    "sill": (None, ()),                                                         # None: trim; stairs, else full
    "shutter": (None, ()),                                                      # None: trim; no trapdoor, no shutter
    "door": ("spruce_planks", ("door_south",)),
    "garage": ("white_concrete", ("full",)),
    "floor": ("spruce_planks", ("full",)),
    "chimney": ("bricks", ("full",)),
    "cap": ("stone_bricks", ("slab_bottom",)),
    "skylight": ("glass", ("full",)),
    "column": ("smooth_quartz", ("full",)),
    "railing": ("dark_oak_planks", ()),                 # a fence, else a wall, else full blocks
    "dome": ("oxidized_cut_copper", ("full",)),
    "awning": ("red_nether_bricks", ("slab_bottom",)),
    "dial": ("smooth_quartz", ("full",)),                # a clock's face
    "hands": ("black_concrete", ("full",)),              # a clock's hands
    "metal": ("polished_blackstone", ("full", "slab_bottom", "slab_top")),     # fire escapes, a tank's legs
    "bars": ("iron_block", ("pane",)),                   # iron railings (iron bars)
    "sign": ("smooth_quartz", ("full",)),                # the band a shop's name is on
    "lights": ("sea_lantern", ("full",)),                # a marquee's bulbs
}
FALLBACK = {"roof_edge": "roof", "frame": "trim", "sill": "trim", "shutter": "trim"}
GLASS_ROOF_ROLES = ("roof", "roof_edge")             # glass may cover a roof without the slabs a roof needs

MASS_DEFAULTS = {"y": 0, "storeys": 1, "storey_h": 5, "plinth": 0, "corner_trim": True, "shape": "box",
                 "open": False,            # posts (columns) instead of walls: a pavilion, a market hall, a car park
                 "bay": 3,                 # an open mass's posts: every this many blocks along each wall
                 "rail": False,            # an open mass's railing between its posts, on every floor
                 "lower_wall": None,       # {"rows", "block"}: the wall below that row in another block
                 "taper": 0,               # the walls stand this many blocks further in at their top than at their foot
                 "slope": False,           # tapered walls are a steep roof: a stair on every step they take inwards
                 "bow": 0,                 # a bowed mass's corners stand this many blocks behind its middle
                 "prow": 3,                # a wedge's width at its front end
                 "arm": 0,                 # half how wide each wing of a tripod is
                 "setbacks": None,         # a tripod's: [[row, [front, right, left], half how wide they are], ...], how far its wings reach from there up
                 "panes": [],              # a wall with floor lines: [[row, [blocks]], ...], the blocks its rows repeat from there up
                 "belts": [],              # rows of a wall with floor lines that run round it as plain bands
                 "jetty": 0,               # each storey over the first stands out this many blocks further
                 "recess": None,           # {"u", "w", "d", "h", "posts"}: the front wall's lowest `h` rows set back
                                           # `d` blocks from `u` for `w`, posts at the front at those `u`s
                 "jetty_sides": ["south"]}  # the walls that stand out (a jettied timber-framed house's street side)
ROOF_DEFAULTS = {"type": "gable", "pitch": 1.0, "overhang": 1, "parapet": 1, "high": "north",
                 "battlements": False, "squash": 1.0,
                 "skirt": 0,               # > 0: only this many rows of slope from the eave (a pagoda tier's)
                 "gable_end": "plain",
                 "clip": 0,                # a gable's ends hipped over their top rows (a jerkinhead)
                 "gablet": 0,              # a hip's (or pagoda's) top rows ending in small gables (hip-and-gable)
                 "deck": 0,                # a hip or pyramid cut flat this many rows below its peak
                 "rail": False,            # a railing round a flat roof's edge or a cut roof's deck
                 "profile": "round",       # a dome roof's: round, onion or pointed
                 "keep_pitch": False}      # a cone or spire at its own pitch (else 63 / 72 degrees)
OPENING_DEFAULTS = {
    "window": {"w": 2, "h": 3, "mullions": [], "frame": True, "sill": True, "shutters": False, "style": "rect"},
    "arch": {"w": 3, "h": 4, "frame": True},
    "door": {"w": 1, "h": 2, "frame": True},
    "garage": {"w": 5, "h": 4, "frame": True, "lights": False},
    "panel": {"material": None},
    "round": {"w": 3, "h": 3, "frame": True},
}
FEATURE_DEFAULTS = {"chimney": {"w": 2, "d": 2, "cap": True}, "skylight": {"w": 3, "h": 3, "frame": True},
                    "portico": {"depth": 3, "columns": 0, "pediment": True, "height": 0, "lift": 0, "thick": 1, "grand": False,
                                "back": 0, "carved": True, "pitch": 0.5},
                    "porch": {"depth": 3, "height": 4, "railing": True, "wrap": False, "wrap_side": "right",
                              "deck": True, "posts": None, "support": None, "rail": "fence", "gable": False, "thick": 1},
                    "balcony": {"depth": 1, "y": 0, "posts": None, "support": None, "rail": "fence"},
                    "dormer": {"w": 3, "h": 2},
                    "bay": {"depth": 1, "y": 1, "h": 3, "round": False},
                    "dome": {"squash": 1.0, "drum": 0, "lantern": False},
                    "stack": {"r": 1},
                    "canopy": {"posts": 6},
                    "awning": {"y": 4, "depth": 2},
                    "sails": {"length": 0},
                    "gallery": {},
                    "lantern": {"h": 3, "open": False, "cap": "", "shrink": -1, "w": 0, "on_roof": False},
                    "finial": {"h": 0, "rings": True, "solid": 0, "foot": 0, "material": None, "cross": False},
                    "deck": {"depth": 3, "y": 0, "stairs": "right", "rail": True},
                    "veranda": {"depth": 3, "levels": 2, "roof": "shed", "posts": None, "support": None, "rail": "fence"},
                    "steps": {"top": 0, "rise": 1, "rail": False, "grand": False, "tread": 1, "out": 0, "cheek": 0,
                              "landing": 0},
                    "clock": {"r": 1, "j": -1, "t": -1, "grand": False, "out": 0, "surround": None, "ring": None, "corner": None},
                    "turret": {"corner": "front_right", "r": 2, "start": -1, "top": 3, "cap": "cone"},
                    "tank": {"r": 3, "h": 4, "legs": 6, "y": -1},
                    "fire_escape": {"depth": 2},
                    "marquee": {"y": 3, "depth": 3, "h": 2},
                    "sign": {"y": 4, "h": 2},
                    "bell_gable": {"w": 7, "h": 6, "bells": 2},
                    "arcade": {"y": 1, "h": 9, "depth": 3, "arches": 3, "columns": "none", "thick": 2, "beam": 3, "beyond": 0},
                    "statue": {"w": 1, "o": 2, "y": 0, "base": 2, "figure": "standing", "size": 1, "material": None},
                    "lucarnes": {"y": 1, "n": 3, "w": 3, "h": 2, "material": None, "tip": None},
                    "relief": {"u": 0, "w": 0, "y": 0, "h": 1, "out": 1, "every": 0, "times": 0, "rise": 0, "rows": 1,
                               "shape": "full", "material": None},
                    "balustrade": {"y": -1, "out": 0},
                    "pinnacles": {"h": 6, "w": 1, "y": -1, "out": 0, "mid": False, "material": None, "tip": None}}


class BlueprintError(ValueError):
    """A blueprint that cannot be built; the message lists every problem found."""


def material_index(name: str) -> int | None:
    """Vocabulary index of a block name ("bricks" or "minecraft:bricks"), or None."""
    return V.MATERIAL_INDEX.get(name if name.startswith("minecraft:") else "minecraft:" + name)


def shape_ok(shape: str, name: str) -> bool:
    m = material_index(name)
    return m is not None and bool(V.VALID[V.SHAPE_INDEX[shape], m])


def resolve_materials(*layers: dict) -> dict:
    """role -> block name, later layers over earlier, over the defaults; the roles that
    default to another role's block follow it."""
    out = {role: block for role, (block, _) in ROLES.items()}
    for layer in layers:
        out.update({k: v for k, v in (layer or {}).items() if v is not None})
    for role, base in FALLBACK.items():
        if out[role] is None:
            out[role] = out[base]
    return out


def mass_bounds(m: dict) -> tuple:
    """(x0, x1, z0, z1), inclusive."""
    return m["x"], m["x"] + m["w"] - 1, m["z"], m["z"] + m["d"] - 1


def wall_rows(m: dict) -> int:
    return int(m["walls"]) if "walls" in m else int(m["storeys"]) * int(m["storey_h"])


def wall_length(m: dict, side: str) -> int:
    return m["w"] if side in ("south", "north") else m["d"]


def load(src) -> dict:
    """A blueprint (path, JSON text or dict) with every default filled in; raises
    BlueprintError listing every problem."""
    if isinstance(src, dict):
        bp = copy.deepcopy(src)
    else:
        text = Path(src).read_text(encoding="utf-8") if not str(src).lstrip().startswith("{") else str(src)
        bp = json.loads(text)
    errors = []
    if bp.get("format", FORMAT) not in FORMATS:
        errors.append(f"format: one of {FORMATS}, got {bp.get('format')!r}")
    bp["format"] = FORMAT
    bp.setdefault("materials", {})
    masses = bp.setdefault("masses", [])
    if not masses:
        errors.append("masses: at least one mass is needed")
    ids = set()
    for i, m in enumerate(masses):
        where = f"masses[{i}]"
        for k in ("x", "z", "w", "d"):
            if not isinstance(m.get(k), int):
                errors.append(f"{where}.{k}: an integer is needed")
        for k, v in MASS_DEFAULTS.items():
            m.setdefault(k, v)
        m.setdefault("id", f"m{i}")
        if m["id"] in ids:
            errors.append(f"{where}.id: {m['id']!r} is used twice")
        ids.add(m["id"])
        if any(not isinstance(m.get(k), int) for k in ("w", "d")):
            continue
        if m["w"] < 3 or m["d"] < 3:
            errors.append(f"{where}: walls need w and d of at least 3")
        if m["shape"] not in SHAPES:
            errors.append(f"{where}.shape: one of {SHAPES}, got {m['shape']!r}")
        low = m["lower_wall"]
        if low is not None and not (isinstance(low, dict) and isinstance(low.get("rows"), int)
                                    and material_index(str(low.get("block"))) is not None):
            errors.append(f"{where}.lower_wall: rows and a known block, got {low!r}")
        m["decor"] = list(m.get("decor") or [])
        for dec in m["decor"]:
            if dec not in DECOR:
                errors.append(f"{where}.decor: one of {DECOR}, got {dec!r}")
        rec = m["recess"]
        if rec is not None and not (isinstance(rec, dict) and all(isinstance(rec.get(k), int) for k in ("u", "w", "d", "h"))
                                    and rec["u"] >= 0 and 1 <= rec["w"] <= m["w"] - rec["u"] and 1 <= rec["d"] <= m["d"] - 3
                                    and 2 <= rec["h"] < wall_rows(m) and m["shape"] == "box"):
            errors.append(f"{where}.recess: u, w, d and h inside a box mass's front wall, got {rec!r}")
        rows = wall_rows(m)
        if rows < 2:
            errors.append(f"{where}: walls need at least 2 rows")
        m.setdefault("floors", [k * int(m["storey_h"]) for k in range(max(1, rows // int(m["storey_h"])))])
        if isinstance(m["plinth"], int):
            m["plinth"] = {s: m["plinth"] for s in SIDES}
        else:
            m["plinth"] = {s: int(m["plinth"].get(s, 0)) for s in SIDES}
        roof = m.setdefault("roof", {})
        for k, v in ROOF_DEFAULTS.items():
            roof.setdefault(k, v)
        roof.setdefault("ridge", "x" if m["w"] >= m["d"] else "z")
        if roof["type"] not in ROOF_TYPES:
            errors.append(f"{where}.roof.type: one of {ROOF_TYPES}, got {roof['type']!r}")
        if float(roof["pitch"]) not in PITCHES + LOW_PITCHES:
            errors.append(f"{where}.roof.pitch: one of {PITCHES}, got {roof['pitch']!r}")
        roof["pitch"] = float(roof["pitch"])
        if roof["ridge"] not in ("x", "z"):
            errors.append(f"{where}.roof.ridge: 'x' or 'z', got {roof['ridge']!r}")
        if roof["high"] not in SIDES:
            errors.append(f"{where}.roof.high: one of {SIDES}, got {roof['high']!r}")
        if not 0 <= int(roof["overhang"]) <= 3:
            errors.append(f"{where}.roof.overhang: 0 to 3, got {roof['overhang']!r}")
        if roof["gable_end"] not in GABLE_ENDS:
            errors.append(f"{where}.roof.gable_end: one of {GABLE_ENDS}, got {roof['gable_end']!r}")
        if int(roof["skirt"]) < 0:
            errors.append(f"{where}.roof.skirt: 0 or more rows, got {roof['skirt']!r}")
        if int(m.get("jetty", 0)) < 0 or any(s not in SIDES for s in m.get("jetty_sides", [])):
            errors.append(f"{where}: jetty is 0 or more blocks, jetty_sides some of {SIDES}")
        if not 0 <= 2 * int(m["taper"]) <= min(m["w"], m["d"]) - 3:
            errors.append(f"{where}.taper: at least 3 blocks must be left at the top, got {m['taper']!r}")
        if not 0 <= int(m["bow"]) <= m["d"] - 3:
            errors.append(f"{where}.bow: 0 to {m['d'] - 3} blocks, got {m['bow']!r}")
        if m["shape"] == "wedge" and not (isinstance(m["prow"], int) and 1 <= m["prow"] <= m["w"] and roof["type"] == "flat"):
            errors.append(f"{where}: a wedge has a prow of 1 to {m['w']} blocks and a flat roof, got {m['prow']!r}, {roof['type']!r}")
        if m["shape"] == "tripod":
            steps = m["setbacks"]
            if not (isinstance(m["arm"], int) and m["arm"] >= 2 and roof["type"] == "flat" and isinstance(steps, list) and steps
                    and all(isinstance(q, (list, tuple)) and len(q) in (2, 3) and len(q[1]) == 3 for q in steps) and steps[0][0] == 0):
                errors.append(f"{where}: a tripod has wings (arm: 2 or more blocks), setbacks from row 0 with three reaches each and "
                              f"a flat roof")
        if roof["profile"] not in DOME_PROFILES:
            errors.append(f"{where}.roof.profile: one of {DOME_PROFILES}, got {roof['profile']!r}")
        if int(roof["clip"]) < 0 or int(roof["deck"]) < 0 or int(roof["gablet"]) < 0:
            errors.append(f"{where}.roof: clip, deck and gablet are 0 or more rows")
    by_id = {m["id"]: m for m in masses if isinstance(m.get("w"), int) and isinstance(m.get("d"), int)}
    for i, o in enumerate(bp.setdefault("openings", [])):
        where = f"openings[{i}]"
        kind = o.get("kind")
        if kind not in OPENING_KINDS:
            errors.append(f"{where}.kind: one of {OPENING_KINDS}, got {kind!r}")
            continue
        for k, v in OPENING_DEFAULTS[kind].items():
            o.setdefault(k, copy.deepcopy(v))
        if kind == "door":
            o["h"] = max(2, int(o["h"]))
        m = by_id.get(o.get("mass"))
        if m is None:
            errors.append(f"{where}.mass: no mass {o.get('mass')!r}")
            continue
        if o.get("side") not in SIDES:
            errors.append(f"{where}.side: one of {SIDES}, got {o.get('side')!r}")
            continue
        for k in ("u", "y", "w", "h"):
            if not isinstance(o.get(k), int):
                errors.append(f"{where}.{k}: an integer is needed")
        if any(not isinstance(o.get(k), int) for k in ("u", "y", "w", "h")):
            continue
        if o["u"] < 0 or o["u"] + o["w"] > wall_length(m, o["side"]) or o["w"] < 1:
            errors.append(f"{where}: u {o['u']} + w {o['w']} is off the {wall_length(m, o['side'])}-block wall")
        # a window may rise into the gable over the walls (an attic's, a rose window): it only replaces wall
        in_gable = kind == "round" or kind in ("window", "panel") and (m.get("roof") or {}).get("type", "flat") != "flat"
        if o["y"] < 0 or (not in_gable and o["y"] + o["h"] > wall_rows(m)) or o["h"] < 1:
            errors.append(f"{where}: y {o['y']} + h {o['h']} is off the {wall_rows(m)}-row wall")
        if kind == "window":
            if o["style"] not in WINDOW_STYLES:
                errors.append(f"{where}.style: one of {WINDOW_STYLES}, got {o['style']!r}")
            if o["frame"] not in (True, False, "top"):
                errors.append(f"{where}.frame: true, false or 'top', got {o['frame']!r}")
            o["mullions"] = [int(t) for t in o["mullions"]]
            if any(not 0 <= t < o["w"] for t in o["mullions"]):
                errors.append(f"{where}.mullions: offsets inside the opening (0 to {o['w'] - 1})")
        if kind == "panel" and o.get("material") is not None and material_index(o["material"]) is None:
            errors.append(f"{where}.material: unknown block {o['material']!r}")
    for i, f in enumerate(bp.setdefault("features", [])):
        where = f"features[{i}]"
        kind = f.get("kind")
        if kind not in FEATURE_KINDS:
            errors.append(f"{where}.kind: one of {FEATURE_KINDS}, got {kind!r}")
            continue
        for k, v in FEATURE_DEFAULTS[kind].items():
            f.setdefault(k, v)
        need = {"chimney": ("x", "z", "top"), "stack": ("x", "z", "top"), "canopy": ("x0", "z0", "x1", "z1", "top"),
                "skylight": ("u", "v"), "dormer": ("u",), "sails": (), "gallery": ("y",), "lantern": (), "dome": (),
                "finial": (), "clock": (), "turret": (), "tank": (), "bell_gable": (), "relief": (), "lucarnes": (), "pinnacles": (), "balustrade": ()}
        need.update({k: ("u", "w") for k in WALL_FEATURES})
        for k in need[kind]:
            if not isinstance(f.get(k), int):
                errors.append(f"{where}.{k}: an integer is needed")
        if kind in ("chimney", "stack", "canopy") or (kind in ("dome", "tank") and "mass" not in f):
            if kind in ("dome", "tank") and not all(isinstance(f.get(k), int) for k in ("x", "z", "r", "y")):
                errors.append(f"{where}: a {kind} needs a mass, or x, z, r and y")
            continue
        if kind == "turret" and f["corner"] not in TURRET_CORNERS:
            errors.append(f"{where}.corner: one of {TURRET_CORNERS}, got {f['corner']!r}")
        if kind == "dome" and f.get("profile", "round") not in DOME_PROFILES:
            errors.append(f"{where}.profile: one of {DOME_PROFILES}, got {f.get('profile')!r}")
        if kind == "statue" and f["figure"] not in FIGURES:
            errors.append(f"{where}.figure: one of {FIGURES}, got {f['figure']!r}")
        m = by_id.get(f.get("mass"))
        if m is None:
            errors.append(f"{where}.mass: no mass {f.get('mass')!r}")
        elif kind in ("skylight", "dormer", "sails", "clock", "bell_gable", *WALL_FEATURES, *ALL_ROUND) and f.get("side") not in SIDES \
                and not (kind in ALL_ROUND and f.get("side") == "all"):
            errors.append(f"{where}.side: one of {SIDES}, got {f.get('side')!r}")
    site = bp.setdefault("site", {})
    for k in ("ground", "boxes", "bushes", "trees"):
        site.setdefault(k, [])
    site.setdefault("seed", 0)
    for i, g in enumerate(site["ground"]):
        g.setdefault("material", "grass_block")
        g.setdefault("under", "dirt")
        g.setdefault("depth", 3)
        for k in ("x0", "z0", "x1", "z1", "top"):
            if not isinstance(g.get(k), int):
                errors.append(f"site.ground[{i}].{k}: an integer is needed")
    for i, b in enumerate(site["boxes"]):
        b.setdefault("shape", "full")
        if b["shape"] not in V.SHAPE_INDEX:
            errors.append(f"site.boxes[{i}].shape: unknown shape {b['shape']!r}")
        elif b.get("material") != "air" and not shape_ok(b["shape"], str(b.get("material"))):
            errors.append(f"site.boxes[{i}]: {b.get('material')!r} has no {b['shape']!r}")
    for i, b in enumerate(site["bushes"]):
        b.setdefault("r", 2)
        b.setdefault("material", "azalea_leaves")
    for i, t in enumerate(site["trees"]):
        t.setdefault("h", 9)
        t.setdefault("kind", "oak")
        if material_index(f"{t['kind']}_log") is None or material_index(f"{t['kind']}_leaves") is None:
            errors.append(f"site.trees[{i}].kind: no {t['kind']}_log / {t['kind']}_leaves block")
    for where, layers in [("materials", [bp["materials"]])] + [
            (f"masses[{i}].materials", [bp["materials"], m.get("materials")]) for i, m in enumerate(masses)
            if m.get("materials")]:
        for role, block in resolve_materials(*layers).items():
            if role not in ROLES:
                errors.append(f"{where}.{role}: unknown role (roles: {', '.join(ROLES)})")
                continue
            for shape in ROLES[role][1]:
                # a glass roof (a glasshouse's) has no slabs: its slopes step in full blocks
                if not shape_ok(shape, block) and not (role in GLASS_ROOF_ROLES and "glass" in block and
                                                       shape_ok("full", block)):
                    errors.append(f"{where}.{role}: {block!r} has no {shape!r} block")
    for g in site["ground"]:
        for k in ("material", "under"):
            if material_index(g[k]) is None:
                errors.append(f"site.ground: unknown block {g[k]!r}")
    if errors:
        raise BlueprintError("; ".join(errors))
    return bp
