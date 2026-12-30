"""The parts of grand buildings, drawn into a build (`build.Canvas`): columns with a base and a
capital under an entablature and a pediment, an arcade of deep arches with columns between them,
flights of steps between side blocks, statues, large clock faces, pinnacles, and `relief`: strips,
bands and ledges that stand out from a wall.

Each is a feature of the blueprint (`spec.FEATURE_KINDS`) with the arguments every feature gets; a portico, steps and a clock are
these with their `grand` set, and the plain ones of `parts` without.
"""
from __future__ import annotations

import math

from .build import BACK, LEFT, OUT, RIGHT, Canvas, _along, _empty, _row, footprint, local, perimeter
from .materials import block_lab
from .spec import mass_bounds, shape_ok, wall_length, wall_rows

FLUTED = {"smooth_quartz": "quartz_pillar", "quartz_block": "quartz_pillar"}      # a column's shaft, where its block has a fluted one
RAILS = ("diorite", "sandstone", "andesite", "stone_bricks", "mud_bricks", "bricks", "granite", "tuff_bricks", "cobbled_deepslate")   # low walls
FACES = ("south", "east", "north", "west")
BRICK = ("bricks", "mud_bricks", "nether_bricks", "red_nether_bricks")      # walls whose temple front is of another stone


def _open(c) -> bool:
    """Room for what stands before a wall: nothing there, or the ground, a plant, a roof or a step."""
    return c is None or c[2][0] in ("site", "plant", "roof", "portico", "out")


def _sides(f: dict) -> tuple:
    return FACES if f.get("side") == "all" else (f["side"],)


def _step_up(block: str, facing: str, top: bool = True) -> str:
    """An upside-down (or, `top` False, upright) stair of a block; a full block where it has none."""
    shape = ("stairs_top_" if top else "stairs_") + facing
    return shape if shape_ok(shape, block) else "full"


# --- columns ----------------------------------------------------------------------------

def shaft(thick: int) -> list:
    """The (dt, do) cells of a round column `thick` blocks across, from its corner."""
    if thick <= 2:
        return [(a, b) for a in range(thick) for b in range(thick)]
    c, r = (thick - 1) / 2, thick / 2
    return [(a, b) for a in range(thick) for b in range(thick) if math.hypot(a - c, b - c) <= r - (0.12 if thick == 3 else 0.0)]


def column(cv: Canvas, m: dict, side: str, t0: int, o0: int, j0: int, j1: int, thick: int, mats: dict, owner, can=_open,
           half: bool = False) -> None:
    """A column from row `j0` up to `j1` (not in it): a square foot, a round shaft and a capital that spreads. `half`:
    it stands against its wall, whose own cells it leaves alone."""
    body = FLUTED.get(mats["column"], mats["column"])
    square = [(a, b) for a in range(thick) for b in range(thick)]
    for a, b in shaft(thick):
        for j in range(j0, j1):
            cv.put(local(m, side, t0 + a, j, o0 + b), "full", body, owner, can)
    if thick >= 3:                                      # its corners closed at the foot and at the head
        for a, b in square:
            for j in (j0, j1 - 1):
                cv.put(local(m, side, t0 + a, j, o0 + b), "full", mats["column"], owner, can)
    if j1 - j0 < 5:
        return
    ring = [(a, b) for a in range(-1, thick + 1) for b in range(-1, thick + 1)
            if (a in (-1, thick)) != (b in (-1, thick))]
    for a, b in ring:
        if half and o0 + b < 1:
            continue
        p = (t0 + a, o0 + b)
        toward = RIGHT[side] if a == -1 else LEFT[side] if a == thick else BACK[side] if b == thick else side
        if thick >= 2:
            cv.put(local(m, side, p[0], j0, p[1]), "slab_bottom" if shape_ok("slab_bottom", mats["trim"]) else "full",
                   mats["trim"], owner, can)
        cv.put(local(m, side, p[0], j1 - 1, p[1]), _step_up(mats["trim"], toward), mats["trim"], owner, can)


def _spread(n: int, lo: int, hi: int) -> list:
    """`n` places from `lo` to `hi`, evenly and the same on both sides of the middle."""
    if n <= 1:
        return [(lo + hi) // 2]
    gap = (hi - lo) / (n - 1)
    left = [lo + int(round(k * gap)) for k in range((n + 1) // 2)]
    return sorted({*left, *(lo + hi - v for v in left)})


def entablature(cv: Canvas, m: dict, side: str, u: int, w: int, depth: int, j: int, rows: int, mats: dict, owner, can=_open) -> int:
    """What lies on a row of columns: a plain beam, a band under it for lettering or carving, a row of small blocks
    (dentils) and a ledge standing out a block over them. Returns the row above it."""
    rows = max(2, rows)
    for t in range(u, u + w):
        for o in range(1, depth + 1):
            for k in range(rows):
                edge = o == depth or t in (u, u + w - 1)
                frieze = edge and rows >= 3 and k == rows - 2
                cv.put(local(m, side, t, j + k, o), "full", mats["wall" if frieze else "trim"], owner, can)
    for t in range(u - 1, u + w + 1):
        for o in range(1, depth + 2):
            if t in (u - 1, u + w) or o == depth + 1:
                toward = RIGHT[side] if t == u - 1 else LEFT[side] if t == u + w else BACK[side]
                corner = t in (u - 1, u + w) and o == depth + 1
                if corner or (t if o == depth + 1 else o) % 2 == 0:
                    cv.put(local(m, side, t, j + rows - 1, o), _step_up(mats["trim"], toward), mats["trim"], owner, can)
                cv.put(local(m, side, t, j + rows, o), "slab_bottom" if shape_ok("slab_bottom", mats["trim"]) else "full",
                       mats["trim"], owner, can)
    for t in range(u, u + w):                           # the ledge's own row, closed behind its edge
        for o in range(1, depth + 1):
            cv.put(local(m, side, t, j + rows, o), "full", mats["trim"], owner, can)
    return j + rows + 1


def pediment(cv: Canvas, m: dict, side: str, u: int, w: int, depth: int, j: int, mats: dict, owner, back: int = 0,
             carved: bool = True, can=_open, pitch: float = 0.5) -> int:
    """A low triangular gable over an entablature: a sloping ledge standing out in front, the triangle set back behind it
    (with `carved` figures in it, highest in the middle), and its roof running back to the wall and `back` blocks over it; it rises `pitch` a block."""
    top = 0
    half = (w + 2) / 2
    for t in range(u - 1, u + w + 1):
        k = min(t - (u - 1), (u + w) - t)
        up, rest = divmod(int(2 * pitch * k + 1e-6), 2)
        up, shape = j + up, "slab_top" if rest else "slab_bottom"
        top = max(top, up)
        for o in range(1 - back, depth + 2):
            edge = o >= depth
            block = mats["trim"] if edge else mats["roof"]
            cv.put(local(m, side, t, up, o), shape if shape_ok(shape, block) else "full", block, owner, can)
        if k == 0:
            continue
        for q in range(j, up + (1 if shape == "slab_top" else 0)):
            cv.put(local(m, side, t, q, depth - 1), "full", mats["wall"], owner, can)
            if carved and depth >= 2 and q == j and k > 4:   # figures along its foot, taller towards the middle
                tall = 1 + int(3 * (1 - abs(t - (u + (w - 1) / 2)) / half) ** 1.2)
                if t % 3 != 0:
                    for q2 in range(j, min(j + tall - (t % 3 == 2), up - 1)):
                        cv.put(local(m, side, t, q2, depth), _step_up(mats["trim"], BACK[side], False) if q2 == j + tall - 1 - (t % 3 == 2)
                               else "full", mats["trim"], owner, _empty)
    return top


def portico(cv: Canvas, m: dict, f: dict, mats: dict, pieces, floor) -> None:
    """A temple front: `columns` columns `thick` across on a raised floor, a second row behind them where it is deep
    enough, the entablature, and the pediment (or a balustrade)."""
    side, u, w, D = f["side"], int(f["u"]), int(f["w"]), int(f["depth"])
    owner = ("portico", m["id"])
    lift = int(f.get("lift", 0))
    H = int(f["height"]) or min(wall_rows(m) - 1, lift + 2 * int(m["storey_h"]))
    n = int(f["columns"]) or max(2, w // 5 + 1)
    thick = max(1, min(int(f.get("thick", 1)), D))
    for t in range(u - 1, u + w + 1):                   # the floor they stand on, solid down to the ground
        for o in range(1, D + 2):
            for j in range(0, lift + 1):
                if 0 <= t - u < w and o <= D or lift:
                    cv.put(local(m, side, t, j, o), "full", mats["wall_base"], owner, _open)
    rows = max(2, min(5, round((H - lift) / 7)))
    beam = H - rows
    at = _spread(n, u, u + w - thick)
    for t in at:
        column(cv, m, side, t, D - thick + 1, lift + 1, beam, thick, mats, owner)
    if D >= 3 * thick + 2 and len(at) >= 4:             # a second row, one bay in
        for t in at:
            column(cv, m, side, t, D - 3 * thick, lift + 1, beam, thick, mats, owner)
    if mats["wall"] in BRICK:
        mats = dict(mats, wall=mats["trim"])
    over = entablature(cv, m, side, u, w, D, beam, rows, mats, owner)
    if f["pediment"]:
        pediment(cv, m, side, u, w, D, over, mats, owner, int(f.get("back", 0)), bool(f.get("carved", True)), pitch=float(f.get("pitch") or 0.5))
    else:
        balustrade(cv, [local(m, side, t, over, o) for t in range(u, u + w) for o in range(1, D + 1)
                        if o == D or t in (u, u + w - 1)], mats, owner)


def balustrade(cv: Canvas, cells: list, mats: dict, owner, can=_open) -> None:
    """A stone railing along `cells`: a block every fourth, low walls between, capped."""
    look = block_lab(mats["trim"]) or (80, 0, 0)
    low = mats["trim"] if shape_ok("wall", mats["trim"]) else min(RAILS, key=lambda b: math.dist(block_lab(b), look))
    for k, (x, y, z) in enumerate(sorted(cells, key=lambda p: (p[0], p[2]))):
        post = (x + z) % 4 == 0
        cv.put((x, y, z), "full" if post else "wall", mats["trim"] if post else low, owner, can)


# --- an arcade of deep arches -------------------------------------------------------------

def arch_rows(w: int) -> list:
    """How many blocks in from each side a round arch `w` wide is on each of its upper rows, from its spring up."""
    r, flat = w / 2, max(1, w // 3)                      # its crown is a few blocks wide, not a point
    return [min((w - flat) // 2, max(0, int(round(r - math.sqrt(max(0.0, r * r - (k + 0.35) ** 2)))))) for k in range(int(math.ceil(r)))]


def arcade(cv: Canvas, m: dict, f: dict, mats: dict, pieces, floor) -> None:
    """`arches` round-headed arches through a wall into a porch `depth` blocks deep behind it, `h` rows high from row `y`,
    each with a door in its back wall and glass over it; `columns` between them (none, single or paired) `thick` across,
    standing out from the wall on blocks, under a ledge (`beam` rows) that stands out over them."""
    side, u, w, y, h, D = f["side"], int(f["u"]), int(f["w"]), int(f["y"]), int(f["h"]), int(f["depth"])
    n, thick = max(1, int(f["arches"])), max(1, int(f["thick"]))
    kind = str(f.get("columns", "none"))
    mid, owner = m["id"], ("portico", m["id"])
    wall = mats["wall"]
    each = {"none": 2, "single": thick + 1, "paired": 2 * thick + 2}.get(kind, 2)      # the pier between two arches
    wide = max(3, (w - (n + 1) * each) // n + (2 if kind == "paired" and thick >= 3 else 0))      # a pair hides the rims beside it
    wide -= 1 - wide % 2                                # an odd arch has a middle for its door
    pitch = (w - each) / n
    tops = arch_rows(wide)
    leaf = max(3, h // 6)                               # how high its doors are
    own = lambda c: c is not None and c[2] not in (("site",),)  # noqa: E731
    piers = [round(u + k * pitch) for k in range(n + 1)]
    for k in range(n):
        mid_t = (piers[k] + each + piers[k + 1] - 1) / 2
        a = int(round(mid_t - (wide - 1) / 2))
        for t in range(a - 1, a + wide + 1):
            for o in range(-D - 1, 1):
                for j in range(y - 1, y + h + 1):
                    p = local(m, side, t, j, o)
                    inside = 0 <= t - a < wide and y <= j < y + h
                    into = j - (y + h - len(tops))
                    if inside and into >= 0:
                        inside = tops[into] <= t - a < wide - tops[into]
                    if j == y - 1:
                        cv.put(p, "full", mats["wall_base"], ("floor", mid))
                    elif o == -D - 1:                   # the back wall: a door, a sill, a tall window over it
                        c = t - a - (wide - 1) / 2
                        if inside and abs(c) <= max(1, wide // 5) and j < y + leaf:
                            cv.put(p, "full", mats["door"], ("frame", mid), label="door")
                        elif inside and j > y + leaf and abs(c) < wide / 2 - 1:
                            cv.put(p, "full", mats["window"], ("open", mid), label="window")
                        else:
                            cv.put(p, "full", mats["trim"] if inside and j == y + leaf else wall, ("wall", mid), label="wall")
                    elif inside:
                        cv.put(p, "air", None, None)
                    elif o == 0 and -1 <= t - a <= wide and j >= y:
                        # its rim: the jambs, a block out from the curve, and the row over its crown
                        rim = tops[into] if 0 <= into < len(tops) else 0
                        near = t - a in (rim - 1, wide - rim) if into < len(tops) else tops[-1] <= t - a < wide - tops[-1]
                        cv.put(p, "full", mats["trim"] if near else wall, ("wall", mid), label="wall")
                    else:
                        cv.put(p, "full", wall, ("wall", mid), label="wall")
        for r_, inset in enumerate(tops):               # the arch's edge rounded with upside-down stairs
            j = y + h - len(tops) + r_
            nxt = tops[r_ + 1] if r_ + 1 < len(tops) else None
            for t, facing in ((a + inset, LEFT[side]), (a + wide - 1 - inset, RIGHT[side])):
                if nxt is not None and nxt > inset:      # not on its crown, which stays flat
                    if a + inset < a + wide - 1 - inset:
                        cv.put(local(m, side, t, j, 0), _step_up(mats["trim"], facing), mats["trim"], ("wall", mid), label="trim")
        for j in (y + h, y + h + 1):                    # its keystone
            cv.put(local(m, side, int(round(mid_t)), j, 1), "full" if j == y + h else "slab_bottom", mats["trim"], owner, _open)
    beam = int(f.get("beam", 3))
    head = y + h + 2
    if kind != "none":
        for p0 in piers:
            spots = [p0 + (each - thick) // 2] if kind == "single" else [p0 + 0, p0 + each - thick]
            foot = max(2, h // 7)
            for t in range(p0 - (1 if kind == "paired" else 0), p0 + each + (1 if kind == "paired" else 0)):      # the block they stand on
                for o in range(1, thick + 2):
                    for j in range(min(0, y), y + foot):
                        cv.put(local(m, side, t, j, o), "full", mats["wall_base"] if j < y else mats["trim"], owner, _open)
            for t in spots:
                column(cv, m, side, t, 1, y + foot, head, thick, mats, owner, half=True)
        more = int(f.get("beyond") or 0)               # the beam goes on over the wall beside them
        entablature(cv, m, side, u - more, w + 2 * more, thick + 1, head, beam, mats, owner)


# --- steps, statues ---------------------------------------------------------------------

def steps(cv: Canvas, m: dict, f: dict, mats: dict, pieces, floor) -> None:
    """A broad flight from row `top` down `rise` rows from `out` blocks before the wall, each step `tread` deep, between
    side blocks `cheek` wide that stay as high as its top; `landing` blocks of floor half-way."""
    side, u, w = f["side"], int(f["u"]), int(f["w"])
    top, rise, tread = int(f["top"]), max(1, int(f["rise"])), max(1, int(f.get("tread", 1)))
    out, cheek, landing = int(f.get("out", 0)), int(f.get("cheek", 0)), int(f.get("landing", 0))
    owner, block = ("out", m["id"]), mats["wall_base"]
    o, half = out + 1, rise // 2
    for t in range(u - cheek, u + w + cheek):           # the floor out to the first step
        for q in range(1, out + 1):
            for j in range(top - rise + 1, top + 1):
                cv.put(local(m, side, t, j, q), "full", block, owner, _open)
    for i in range(rise):
        j = top - i
        deep = tread + (landing if i == half and landing else 0)
        for q in range(o, o + deep):
            for t in range(u, u + w):
                last = q == o + deep - 1
                cv.put(local(m, side, t, j, q), _step_up(block, BACK[side], False) if last else "full", block, owner, _open)
                for jj in range(top - rise + 1, j):
                    cv.put(local(m, side, t, jj, q), "full", block, owner, _open)
            for c in range(cheek):
                for t in (u - 1 - c, u + w + c):
                    level = top + 1 if i < half or not landing else top - half
                    if i < rise - 2:
                        for jj in range(top - rise + 1, level + 1):
                            cv.put(local(m, side, t, jj, q), "full" if jj < level else "slab_bottom",
                                   block if jj < level else mats["trim"], owner, _open)
        o += deep


STATUES = {
    # rows from the foot: (dt, dj, do, shape), do counted out from the wall; facing is the way the figure looks
    "standing": [(0, 0, 0, "full"), (0, 1, 0, "full"), (0, 2, 0, "wall"), (0, 0, 1, "in")],
    "seated": [(0, 0, 0, "full"), (1, 0, 0, "full"), (0, 1, 0, "full"), (1, 1, 0, "full"), (0, 0, 1, "full"), (1, 0, 1, "full"),
               (0, 1, 1, "in"), (1, 1, 1, "in"), (0, 2, 0, "full"), (1, 2, 0, "full"), (0, 3, 0, "slab"), (1, 3, 0, "slab"),
               (-1, 0, 0, "full"), (2, 0, 0, "full"), (-1, 1, 0, "slab"), (2, 1, 0, "slab"), (0, 0, 2, "slab"), (1, 0, 2, "slab")],
    "lion": [(0, 0, -3, "in_back"), (0, 0, -2, "full"), (0, 0, -1, "full"), (0, 0, 0, "full"), (0, 0, 1, "slab"), (0, 0, 2, "slab"),
             (1, 0, -3, "in_back"), (1, 0, -2, "full"), (1, 0, -1, "full"), (1, 0, 0, "full"), (1, 0, 1, "slab"), (1, 0, 2, "slab"),
             (0, 1, -1, "slab"), (1, 1, -1, "slab"), (0, 1, 0, "full"), (1, 1, 0, "full"), (0, 2, 0, "full"), (1, 2, 0, "full"),
             (0, 2, 1, "in_top"), (1, 2, 1, "in_top"), (0, 3, 0, "slab"), (1, 3, 0, "slab")],
}


def _cells(ts, js, os_, what="full") -> list:
    return [(t, j, o, what) for t in ts for j in js for o in os_]


LARGE = {    # the same about twice as high
    "standing": _cells((-1, 0, 1), range(5), (0,)) + _cells((0,), range(4), (1,)) + _cells((-1, 1), (0,), (1,), "in") + [(0, 4, 1, "in"), (-1, 5, 0, "slab"),
                (1, 5, 0, "slab"), (0, 5, 0, "full"), (0, 6, 0, "full")],
    "seated": _cells(range(5), range(5), (0,)) + _cells((0, 4), range(3), (1, 2, 3)) + _cells((0, 4), (3,), (1, 2, 3), "slab") + _cells((1, 2, 3), range(6), (1,))
              + _cells((1, 2, 3), range(3), (2, 3)) + _cells((1, 2, 3), (3,), (2,), "in") + _cells((1, 2, 3), (0,), (4,), "in") + [(2, 6, 1, "full"), (2, 7, 1, "slab"),
              (1, 5, 0, "slab"), (2, 5, 0, "full"), (3, 5, 0, "slab")],
    "lion": _cells((0, 1, 2), (0, 1), range(-5, 1)) + _cells((0, 1, 2), (2,), range(-4, 0), "slab") + _cells((0, 1, 2), (2,), (-5,), "in_back") + _cells((0, 2), (0,), (1, 2, 3))
            + _cells((0, 1, 2), (2, 3, 4), (0,)) + _cells((0, 1, 2), (1, 2, 3, 4), (1,)) + [(1, 3, 2, "full"), (1, 4, 2, "in"), (0, 3, 2, "slab"), (2, 3, 2, "slab"),
            (1, 2, 2, "in_top"), (0, 5, 1, "slab"), (1, 5, 1, "slab"), (2, 5, 1, "slab"), (0, 5, 0, "slab"), (1, 5, 0, "slab"), (2, 5, 0, "slab")],
}


def statue(cv: Canvas, m: dict, f: dict, mats: dict, pieces, floor) -> None:
    """A stone figure `o` blocks before a wall at `u`, on a block `base` rows high standing on row `y`: standing, seated, or a
    lying lion, about 3 rows high or (`size` 2) 7; `material` its stone."""
    side, u, o, y = f["side"], int(f["u"]), int(f.get("o", 2)), int(f["y"])
    owner = ("out", m["id"])
    stone = f.get("material") or mats["trim"]
    cells = (LARGE if int(f.get("size") or 1) >= 2 else STATUES)[f.get("figure", "standing")]
    base = int(f.get("base", 2))
    ts, os_ = [c[0] for c in cells], [c[2] for c in cells]
    for t in range(min(ts) - 1, max(ts) + 2):
        for q in range(min(os_) - 1, max(os_) + 2):
            for j in range(base):
                rim = t in (min(ts) - 1, max(ts) + 1) or q in (min(os_) - 1, max(os_) + 1)
                if j == base - 1 and rim and base > 1:
                    cv.put(local(m, side, u + t, y + j, o + q), "slab_bottom", mats["trim"], owner, _open)
                else:
                    cv.put(local(m, side, u + t, y + j, o + q), "full", mats["wall_base"], owner, _open)
    for dt, dj, do, what in cells:
        shape = {"full": "full", "slab": "slab_bottom", "wall": "full", "in": "stairs_" + BACK[side], "in_back": "stairs_" + side,
                 "in_top": "stairs_top_" + BACK[side]}[what]
        cv.put(local(m, side, u + dt, y + base + dj, o + do), shape if shape_ok(shape, stone) else "full", stone, owner, _open)


# --- what stands out from a wall ---------------------------------------------------------

def relief(cv: Canvas, m: dict, f: dict, mats: dict, pieces, floor) -> None:
    """Strips standing `out` blocks out from a wall (0: in it): `w` wide and `h` high from `u`, `y`, again every `every` blocks
    along it (`times` times; 0: as far as the wall goes) and every `rise` rows up it (`rows` times). A pier, a rib, a band, a
    ledge (`shape` slab_top or slab_bottom), a row of brackets (`shape` "bracket": upside-down stairs), a dark slot (`out` 0 in
    dark glass). `side` "all": the same on all four walls; `w` 0: the wall's whole length and round its corners."""
    block = f.get("material") or mats["trim"]
    block = mats.get(block, block)
    shape0 = f.get("shape", "full")
    out = int(f.get("out", 1))
    rows = wall_rows(m)
    h = int(f["h"]) or rows - int(f["y"])
    label = "window" if "glass" in block else "trim"
    for side in _sides(f):
        length = wall_length(m, side)
        whole = int(f["w"]) == 0
        w = length + 2 * out if whole else int(f["w"])
        u0 = -out if whole else int(f["u"])
        every, times = int(f.get("every", 0)), int(f.get("times", 0))
        starts = [u0] if not every else [u0 + k * every for k in range(times or 999) if u0 + k * every + w <= length - (0 if times else u0)]
        for k in range(max(1, int(f.get("rows", 1)))):
            for s in starts:
                for t in range(s, s + w):
                    for j in range(int(f["y"]) + k * int(f.get("rise", 0)), int(f["y"]) + k * int(f.get("rise", 0)) + h):
                        for o in ((0,) if out == 0 else range(1, out + 1)):
                            shape = {"bracket": _step_up(block, BACK[side])}.get(shape0, shape0)
                            if m.get("shape", "box") != "box" and o:
                                p = _along(m, side, t, j)
                                if p is None:
                                    continue
                                p = (p[0] + OUT[side][0] * o, m["y"] + j, p[1] + OUT[side][1] * o)
                            else:
                                p = local(m, side, t, j, o)
                            if out == 0:
                                cv.put(p, shape, block, ("open" if label == "window" else "frame", m["id"]),
                                       lambda c: c is not None and c[2][0] in ("wall", "frame", "open"), label=label)
                            else:
                                cv.put(p, shape if shape_ok(shape, block) else "full", block, ("out", m["id"]), _open, label=label)


def clock(cv: Canvas, m: dict, f: dict, mats: dict, pieces, floor) -> None:
    """A large clock face: a dial `r` blocks round its centre in a dark ring with its twelve hours marked, in a square panel of
    `surround`, `out` blocks out from the wall; on every wall with `side` "all"."""
    r, out = max(3, int(f["r"])), int(f.get("out", 0))
    panel = f.get("surround") or mats["trim"]
    ring = f.get("ring") or mats["hands"]
    corner = f.get("corner") or panel                  # the panel within its border
    for side in _sides(f):
        length = wall_length(m, side)
        tc = int(f["t"]) if int(f["t"]) >= 0 else (length - 1) / 2
        jc = int(f["j"]) if int(f["j"]) >= 0 else wall_rows(m) - 3 - r
        hours = {(round((r - 1) * math.sin(math.pi * k / 6)), round((r - 1) * math.cos(math.pi * k / 6))) for k in range(12)}
        minute = [(q * 0.5, -0.866 * q) for q in range(1, r)]                 # twenty-five past four, near enough
        hour = [(-q * 0.86, -q * 0.5) for q in range(1, max(2, round(r * 0.6)))]
        hands = {(0, 0)} | {(round(a), round(b)) for a, b in minute + hour}
        for i in range(math.floor(tc - r - 1), math.ceil(tc + r + 1) + 1):
            for j in range(jc - r - 1, jc + r + 2):
                dt, dj = i - tc, j - jc
                d = math.hypot(dt, dj)
                at = (round(dt - (0.01 if dt % 1 else 0)), dj)
                edge = max(abs(dt), abs(dj)) > r + 0.5
                block = (panel if edge or (abs(round(dt)) + abs(dj)) % 3 == 0 else corner) if d > r + 0.5 else ring if d > r - 0.5 else mats["hands"] if at in hands else \
                    ring if r >= 5 and at in hours else mats["dial"]
                for o in range(0, out + 1):
                    cv.put(local(m, side, i, j, o), "full", block if o == out else panel, ("frame", m["id"]), label="trim")


def lucarnes(cv: Canvas, m: dict, f: dict, mats: dict, pieces, floor) -> None:
    """A row of `n` small windows standing out of a slope at row `y`: `w` 3 a dark window between posts under a small gable with a
    `tip` on it, `w` 1 only a point of `material`."""
    w, h, y = int(f["w"]), max(1, int(f["h"])), int(f["y"])
    block, owner = f.get("material") or mats["trim"], ("out", m["id"])
    for side in _sides(f):
        at = [t for t in range(-1, wall_length(m, side) + 1) if _stands(m, side, t, y)]
        if len(at) < w + 2:
            continue
        lo, long, n = at[0], len(at), min(int(f["n"]), (len(at) - 1) // (w + 1))
        for k in range(n):
            s = lo + int(round((k + 0.5) * long / n - w / 2))
            if k >= n / 2:                             # the same on both halves
                s = lo + long - w - int(round((n - 1 - k + 0.5) * long / n - w / 2))
            x, fy, z = local(m, side, s, y, 1)
            step = OUT[RIGHT[side]]
            for i in range(w):
                px, pz = x + step[0] * i, z + step[1] * i
                if w == 1:
                    cv.put((px, fy, pz), "full", block, owner, _open)
                    continue
                for j in range(h + 1):
                    glass = i == 1 and j < h
                    shape = _step_up(block, (LEFT if i == 2 else RIGHT)[side], top=False) if j == h and i != 1 else "full"
                    for back in range(0, 4):           # back to the slope behind it
                        q = (px - OUT[side][0] * back, fy + j, pz - OUT[side][1] * back)
                        if back and not _open(cv.cells.get(q)):
                            break
                        cv.put(q, shape, "black_stained_glass" if glass and not back else block, owner, _open, label="window" if glass else "trim")
                if i == 1 and f.get("tip"):
                    cv.put((px, fy + h + 1, pz), "fence", f["tip"], owner, _open)


def _stands(m: dict, side: str, t: int, j: int) -> bool:
    """Whether the wall column `t` still stands at row `j` of a mass whose walls lean in."""
    row = _row(m, j)
    x, _, z = local(m, side, t, j, 0)
    return row["x"] <= x < row["x"] + row["w"] and row["z"] <= z < row["z"] + row["d"]


def pinnacles(cv: Canvas, m: dict, f: dict, mats: dict, pieces, floor) -> None:
    """A small spire on each corner of a mass, `h` rows high from row `y` (-1: its walls' top); `w` 2 or 3: that wide at its foot;
    `mid`: one in the middle of each wall as well."""
    x0, x1, z0, z1 = mass_bounds(m)
    y = m["y"] + (int(f["y"]) if int(f.get("y", -1)) >= 0 else wall_rows(m))
    h, w, out = max(2, int(f["h"])), int(f.get("w", 1)), int(f.get("out", 0))
    owner, block = ("roof", m["id"]), f.get("material") or mats["trim"]
    tip = f.get("tip") or mats["railing"]
    lows = [(x0 - out, z0 - out), (x1 + out - w + 1, z0 - out), (x0 - out, z1 + out - w + 1), (x1 + out - w + 1, z1 + out - w + 1)]
    if f.get("mid"):
        cx, cz = (x0 + x1 - w + 1) // 2, (z0 + z1 - w + 1) // 2
        lows += [(cx, z0 - out), (cx, z1 + out - w + 1), (x0 - out, cz), (x1 + out - w + 1, cz)]
    foot = max(1, h // 2)
    for px, pz in lows:
        for j in range(foot):
            for a in range(w):
                for b in range(w):
                    cv.put((px + a, y + j, pz + b), "full", block, owner, _open)
        c = (px + w // 2, pz + w // 2)
        for j in range(foot, h):
            low = shape_ok("wall", block) and j < h - 1
            cv.put((c[0], y + j, c[1]), "wall" if low else "fence", block if low else tip, owner, _open)


def terrace_caps(cv: Canvas, rings: dict, y0: int, block: str, mid: str) -> None:
    """The flat tops of what a set-back wall leaves standing out below it."""
    before = None
    for j in sorted(rings):
        cells = rings[j][0]
        if before is not None and before - cells:
            for x, z in before - cells:
                cv.put((x, y0 + j - 1, z), "full", block, ("roof", mid))
        before = cells


def railing(cv: Canvas, m: dict, f: dict, mats: dict, pieces, floor) -> None:
    """A stone railing along the top of a mass's wall (from row `y`; -1: over its walls), `out` blocks out from it."""
    y = int(f["y"]) if int(f.get("y", -1)) >= 0 else wall_rows(m)
    out = int(f.get("out", 0))
    if m.get("shape", "box") == "box":
        cells = {local(m, side, t, y, out) for side in _sides(f) for t in range(-out, wall_length(m, side) + out)}
    else:                                              # along the walls as they run
        edge = perimeter(footprint(m, wall_rows(m) - 1))
        cells = {(x, m["y"] + y, z) for (x, z), sides in edge.items() if set(sides) & set(_sides(f))}
    balustrade(cv, list(cells), mats, ("roof", m["id"]), lambda c: c is None or c[2][0] in ("site", "plant", "roof", "out"))


FEATURES = {"arcade": arcade, "balustrade": railing, "statue": statue, "relief": relief, "pinnacles": pinnacles, "lucarnes": lucarnes, "portico": portico, "steps": steps,
            "clock": clock}
