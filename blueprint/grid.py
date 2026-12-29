"""The window grid of a tall wall, read from the photo's pixels.

A tall building has too many windows to outline one by one, but they repeat: the brightness of its
wall goes up and down once a storey, and once a window along each storey. How far apart the repeats
are gives the storeys (counted, where a reading only guesses) and the windows across; the average
of all the repeats shows what one storey looks like: separate windows, bands of glass or glass from
rib to rib, and how much of it is glass. A wall with no clear repeat (a steep view, mirrored glass)
gives nothing.
"""

from __future__ import annotations

import math

import numpy as np

STRIPS = 5                   # overlapping strips up the wall, each asked for its own storey height
SURE = 0.3                   # how alike a wall and the wall one storey up must be (a correlation)
ALIKE = 0.12                 # neighbouring strips' storeys differ by less than this
FAINT = 0.15                 # the same for the windows along a storey, where two heights agree on them
LINES = -0.9                 # a wall's brightness is that lopsided where thin dark lines run between light panes
LEAST = 6                    # fewer storeys than this are outlined and counted by the model
POINT = 0.4                  # narrower than this share of its foot, a tower that ends in a point is its crown
STEP = 0.12                  # a wall that steps back by less than this share of the tower's width goes straight on
REACH = 2.5                  # a count this many times off what every reading says is of something else


def _smooth(a: np.ndarray, n: int) -> np.ndarray:
    k = np.hanning(2 * n + 3)[1:-1]
    p = np.cumsum(np.pad(a, [(n + 1, n)] + [(0, 0)] * (a.ndim - 1), mode="edge"), 0) if n > 40 else None
    if p is not None:                                  # (a box is as good as a bell for a wide one, and quick)
        return (p[2 * n + 1:] - p[:-2 * n - 1]) / (2 * n + 1)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, (n, n), mode="edge"), k / k.sum(), "valid"), 0, a)


def _repeat(g: np.ndarray, lo: int, hi: int) -> tuple:
    """(period in pixels, how alike 0-1) of a wall along its first axis; (0, 0) where nothing repeats."""
    n = len(g)
    if n < 3 * lo or hi <= lo + 1:
        return 0.0, 0.0
    d = g - _smooth(g, max(2, min(hi, n // 3)))
    d = d - d.mean(0)
    power = (d * d).sum() + 1e-6
    r = np.array([(d[:n - k] * d[k:]).sum() * n / (n - k) / power for k in range(min(hi + 2, n // 2))])
    tops = [(float(r[k]), k) for k in range(lo, len(r) - 1) if r[k] >= r[k - 1] and r[k] > r[k + 1] and r[k] > 0]
    if not tops:
        return 0.0, 0.0
    v, k = next(t for t in sorted(tops, key=lambda t: t[1]) if t[0] >= 0.75 * max(tops)[0])       # the shortest that is nearly the best
    a, b, c = r[k - 1], r[k], r[k + 1]
    return k + 0.5 * (a - c) / (a - 2 * b + c - 1e-9), v


def _along(q: np.ndarray, least: float) -> float | None:
    """How far apart the windows along a storey are, in pixels: asked of stretches of the wall side by side, each at
    three heights (a wall round a corner has its own); None where hardly any stretch says the same twice."""
    high, wide = q.shape
    lo, said = max(4, int(least)), []
    for s in range(4):
        a, b = int(wide * s / 5), int(wide * (s + 2) / 5)
        got = [_repeat(q[int(high * y):int(high * (y + 0.3))].T[a:b], lo, int((b - a) / 2.2)) for y in (0.1, 0.35, 0.6)]
        got = [g for g in got if g[1] >= FAINT]
        same = [g[0] for g in got if any(h is not g and abs(h[0] / g[0] - 1) < 0.06 for h in got)]
        if same:
            said.append(float(np.median(same)))
    return float(np.median(said)) if len(said) >= 2 else None


def read(rgb: np.ndarray, wall) -> dict | None:
    """What repeats on an outlined wall (`wall`: its box, fractions of the photo): {"storey" (a storey's height, a
    fraction of the photo's), "storeys", "across" (windows along a storey, None where they do not repeat), "dark",
    "light" and "most" (the colours of its dark and its light places, and of all but the dark ones), "lines" (thin
    dark lines run between light panes)}; None where nothing does."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = (min(n, max(0, int(round(v * n)))) for v, n in zip(wall, (w, h, w, h)))
    part = np.asarray(rgb[y0:y1, x0:x1, :3], np.float64)
    q = part.mean(-1)
    high, wide = q.shape
    if high < 60 or wide < 24:
        return None
    mid = q[:, int(0.1 * wide):int(0.9 * wide)]
    got = []
    for s in range(STRIPS):
        a, b = int(high * s / (STRIPS + 1)), int(high * (s + 2) / (STRIPS + 1))
        got.append(_repeat(mid[a:b], 4, int((b - a) / 2.5)))
    same = [p for m, n in zip(got, got[1:]) if min(m[1], n[1]) >= SURE and abs(m[0] / n[0] - 1) < ALIKE for p in (m, n)]
    if not same:
        return None
    storey = float(np.median([p[0] for p in same]))
    # (a window and the pier beside it are not narrower than a third of a storey is high: brick and ribs are)
    pitch = _along(q, 0.3 * storey)
    ys, xs = slice(int(0.1 * high), int(0.85 * high)), slice(int(0.12 * wide), int(0.88 * wide))
    flat = (q - _smooth(q, max(3, int(1.5 * storey))))[ys, xs]
    lo, hi = np.percentile(flat, [20, 80])
    colour = {k: [round(float(v)) for v in part[ys, xs][at].mean(0)] for k, at in (
        ("dark", flat <= lo), ("light", flat >= np.percentile(flat, 60)), ("most", flat > np.percentile(flat, 40)))}
    lines = float(((flat - flat.mean()) ** 3).mean() / (flat.std() ** 3 + 1e-6)) < LINES
    return {"storey": storey / h, "storeys": high / storey, "across": wide / pitch if pitch else None, "lines": bool(lines), **colour}


def believed(got: dict | None, said) -> bool:
    """Whether a count of storeys can be true: within reach of what the readings `said` (a wall's boards and bricks
    repeat too, many times a storey)."""
    said = [n for n in said if n]
    return bool(got and said and max(said) >= LEAST and any(1 / REACH <= got["storeys"] / n <= REACH for n in said if n >= LEAST))


def risen(mask: np.ndarray, wall, storey: float) -> float:
    """Where the wall of an outlined block ends at the top (a fraction of the photo): where it was outlined, or as far
    up as the building goes on above it at least half as wide."""
    h, w = mask.shape
    x0, x1, y = int(wall[0] * w), int(math.ceil(wall[2] * w)), int(wall[1] * h)
    wide = mask[:, x0:x1].sum(1) >= 0.5 * (x1 - x0)
    top = y
    while top > 0 and wide[top - 1]:
        top -= 1
    return top / h if (y - top) / h > 2 * storey else wall[1]


def profile(mask: np.ndarray, blocks: list, storey: float, pointed: bool, stepped: bool,
            leans: bool = False) -> dict | None:
    """How a tower narrows on its way up, from its cut-out: {"tiers": [[storeys, width], ...] from the ground, their
    widths as shares of the lowest one's, "taper": how wide the top of leaning walls is (None: they stand upright),
    "crown": {"storeys", "wide"} the point it ends in, only where the reading has one (`pointed`)}. `blocks`: its outlined
    walls; `stepped`: the reading has it stepping back, so what narrows bit by bit are steps; `leans`: it has walls leaning in."""
    h, w = mask.shape
    x0, x1 = min(b["wall"][0] for b in blocks), max(b["wall"][2] for b in blocks)
    foot = max(b["wall"][3] for b in blocks)
    a, c = max(0, int((x0 - 0.1 * (x1 - x0)) * w)), int(math.ceil((x1 + 0.1 * (x1 - x0)) * w))
    part = mask[:int(foot * h), a:c]
    rows = np.flatnonzero(part.any(1))
    step = storey * h
    if not pointed:                                    # above its walls is only its roof line, slanting at a corner
        rows = rows[rows >= min(b["wall"][1] for b in blocks) * h - 1]
    if len(rows) < LEAST * step:
        return None
    top, n = int(rows[0]), int((part.shape[0] - rows[0]) / step)
    wide = []
    for k in range(n):                                 # each storey's width, from the ground
        q = part[int(part.shape[0] - (k + 1) * step):int(part.shape[0] - k * step)]
        q = q[q.any(1)]
        wide.append(float(np.median(q.shape[1] - q[:, ::-1].argmax(1) - q.argmax(1))) if len(q) else 0.0)
    wide = np.array([np.median(wide[max(0, k - 1):k + 2]) for k in range(n)])
    wide = np.maximum.accumulate(wide[::-1])[::-1]     # what hides its foot does not make it narrower
    wide = np.minimum(1.0, wide / min(wide[0], (x1 - x0) * w))
    body = n
    if pointed:
        body = int((wide >= POINT).sum())
        if body < LEAST or n - body < 2:
            body = n
    b = wide[:body]
    crown = {"storeys": n - body, "wide": round(float(wide[min(body, n - 1)]), 2)} if body < n else None
    end = float(np.median(b[-max(3, body // 8):]))
    slope = np.interp(np.arange(body), [0, body - 1], [1.0, end])
    if end < 0.8 and not stepped and np.abs(b - slope).mean() < (0.15 if leans else 0.08):
        return {"tiers": [[body, 1.0]], "taper": round(end, 2), "crown": crown}
    tiers = []
    for v in b:
        if tiers and v >= tiers[-1][1] - STEP:
            tiers[-1][0] += 1
        else:
            tiers.append([1, round(float(v), 2)])
    least = max(2, 0.1 * body)
    kept = [tiers[0]]
    for t in tiers[1:]:                                # a storey or two on the way to the next step, or a slanting roof line
        if t[0] >= least:
            kept.append(t)
        else:
            kept[-1][0] += t[0]
    return {"tiers": kept, "taper": None, "crown": crown}


def count(read_: dict, blocks: list, rgb: np.ndarray, mask: np.ndarray) -> None:
    """The storeys, the windows along them and the colour of the glass of a tall building as its walls show them, in
    its outlined `blocks` and in the reading's parts in place of what was guessed (changed in place)."""
    from .massing import source_of
    form = read_.get("form") or {}
    parts = [p for p in form.get("parts") or [] if isinstance(p, dict)]
    if not parts or not blocks or form.get("units"):
        return
    said = [int(_number(p.get("storeys"))) for p in parts]
    if max(said + [b["storeys"] for b in blocks]) < LEAST:
        return
    found = {}
    for b, k in zip(blocks, source_of(blocks, parts)):
        got = read(rgb, b["wall"])
        if not believed(got, (b["storeys"], said[k])):
            continue
        b["wall"][1] = risen(mask, b["wall"], got["storey"])
        b["storeys"] = max(1, round((b["wall"][3] - b["wall"][1]) / got["storey"]))
        found.setdefault(k, []).append((b, got))
    ratio = []
    for k, f in found.items():
        p, storey = parts[k], float(np.median([g["storey"] for _, g in f]))
        n = max(1, round((max(b["wall"][3] for b, _ in f) - min(b["wall"][1] for b, _ in f)) / storey))
        ratio.append(n / max(1, said[k]))
        p["storeys"] = n
        across = [g["across"] for _, g in f if g["across"]]
        if across:
            p["windows_across"] = max(1, round(max(across)))
        g = max(f, key=lambda t: t[1]["storeys"])[1]
        glazed = p.get("window_style") == "curtain" and "glass" in str((form.get("wall") or {}).get("material"))
        p["glass"] = g["most"] if g["lines"] and glazed else g["dark"]
        p["counted"] = True
        if not (g["lines"] and glazed):
            for of in (p, *(b for b, _ in f)):         # its piers, without the windows between them
                of["pier"] = g["light"]
    if found and len(parts) == 1:
        f = found[0]
        pointed = parts[0].get("roof") in ("spire", "pyramid", "cone") or form.get("crown") in ("spire", "pyramid", "antenna")
        form["profile"] = profile(mask, [b for b, _ in f], float(np.median([g["storey"] for _, g in f])), pointed,
                                  isinstance(form.get("tiers"), list) and len(form["tiers"]) > 1,
                                  bool(form.get("tapered") or ((read_.get("looks") or {}).get("features") or {}).get("tapered")))
        if form["profile"]:
            parts[0]["storeys"] = sum(t[0] for t in form["profile"]["tiers"])
    for k, p in enumerate(parts):                      # their heights in metres go with the storeys
        if found and _number(p.get("eave_m")) > 0:
            p["eave_m"] = round(_number(p["eave_m"]) * (p["storeys"] / max(1, said[k]) if k in found else float(np.mean(ratio))), 2)


def masses(form: dict) -> tuple:
    """The ids of the masses a form's counted parts become (`compose`), the tiers above them included."""
    parts = [p for p in form.get("parts") or [] if isinstance(p, dict)]
    out = tuple(f"p{k}" for k, p in enumerate(parts) if p.get("counted"))
    return out + tuple(f"tier{n}" for n in range(1, 10)) if out else ()


def own_colours(colours: dict | None, walls: list) -> None:
    """The photo's colours of the building's parts (`walls`: the parts, or their outlined blocks) with a counted
    wall's own in place of the mean of its wall and its windows (changed in place)."""
    from .segment import lab_colours
    for k, p in enumerate(walls):
        if colours and p.get("pier"):
            lab = tuple(float(v) for v in lab_colours(np.array(p["pier"], float)))
            colours.setdefault("parts", {})[k] = dict((colours.get("parts") or {}).get(k) or {}, wall=lab)
            if len(walls) == 1:
                colours["wall"] = lab


def _number(v) -> float:
    try:
        return float(v or 0)
    except (TypeError, ValueError):
        return 0.0
