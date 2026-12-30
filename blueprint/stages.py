"""How a tower changes on its way up, read from its cut-out.

A clock tower is a shaft, a wider stage with the clock, an open storey, a steep roof, a lantern and a spire; a stepped
skyscraper gets narrower a side at a time. Both are in the outline of the building on the photo: `read` follows its width
from the tip to the ground and cuts it into stretches that go straight up or slope inwards, each with its own colour, its
openings and its ledges, and gives the steps of its left and its right side. `compose` builds a tower's stages from it.
"""
from __future__ import annotations

import numpy as np

ROWS = 240                   # heights the outline is measured at
OFF = 0.018                  # how far off a stretch's line its outline may be (of the tower's width)
PART = 9.0                   # what another stretch has to be worth (in squares of OFF)
HUE = np.array([9.0, 16.0])  # how far off one colour a stretch's rows may be (yellow, light)
SHORT = 0.02                 # no stretch is shorter than this share of the height
SLOPE = 0.22                 # a stretch that narrows by more of its own width than this slopes
SLIM = 3.2                   # a tower is at least this many times as high as wide
CLOCK, SKY = 148, 2          # ADE20K's classes of a clock and of the sky


def sharpen(lab: np.ndarray, mask: np.ndarray, labels: np.ndarray | None) -> np.ndarray:
    """A cut-out with its edges where the colour of the sky beside it ends (a segmentation's own are a few pixels off, and
    leave out what is thin)."""
    if labels is None:
        return mask
    out, w = mask.copy(), mask.shape[1]
    rows = np.flatnonzero(mask.any(1))
    if not len(rows):
        return mask
    for y in range(max(0, int(rows[0]) - 40), int(rows[-1]) + 1):
        xs = np.flatnonzero(mask[y]) if mask[y].any() else np.flatnonzero(mask[rows[0]])
        a, b = int(xs[0]), int(xs[-1])
        far = max(10, int(0.03 * w))
        near = np.r_[max(0, a - 3 * far):max(0, a - far // 2), min(w, b + far // 2):min(w, b + 3 * far)]
        near = near[labels[y, near] == SKY]
        if len(near) < 12:
            continue
        sky = np.median(lab[y, near], 0)
        off = max(9.0, 4.0 * float(np.median(np.linalg.norm(lab[y, near] - sky, axis=1))))
        a, b = max(0, a - far // 2), min(w, b + far // 2 + 1)
        solid = np.linalg.norm(lab[y, a:b] - sky, axis=1) > off
        out[y, a:b] = np.where(np.isin(labels[y, a:b], (SKY,)) | mask[y, a:b], solid, mask[y, a:b])
        if mask[y].any():                              # what lies between its edges is it, whatever its colour
            on = np.flatnonzero(out[y, a:b])
            if len(on):
                inner = a + on[(on > 0.0)]
                mid = (inner >= xs[0] + 0.25 * (xs[-1] - xs[0])) & (inner <= xs[-1] - 0.25 * (xs[-1] - xs[0]))
                if mid.any():
                    out[y, inner[mid].min():inner[mid].max() + 1] = True
    return out


def outline(mask: np.ndarray, wall) -> dict | None:
    """The half widths to the left and to the right of a tower's axis at `ROWS` heights from its foot up, in pixels:
    {"left", "right", "axis", "top", "foot"}. `wall` its outlined box (fractions of the photo)."""
    h, w = mask.shape
    x0, x1, foot = wall[0] * w, wall[2] * w, min(h, int(round(wall[3] * h)))
    room = 0.25 * (x1 - x0)
    a, c = max(0, int(x0 - room)), min(w, int(np.ceil(x1 + room)))
    part = mask[:foot, a:c]
    rows = np.flatnonzero(part.any(1))
    if len(rows) < 60:
        return None
    top = int(rows[0])
    high = part[top:top + max(8, (foot - top) // 3)]
    axis = float(np.median([np.flatnonzero(r).mean() for r in high if r.any()]))
    left, right = np.zeros(foot - top), np.zeros(foot - top)
    for k, r in enumerate(part[top:]):
        xs = np.flatnonzero(r)
        if len(xs):                                    # the stretch of it the axis runs through
            cut = np.split(xs, np.flatnonzero(np.diff(xs) > 3) + 1)
            run = min(cut, key=lambda q: 0 if q[0] <= axis <= q[-1] else min(abs(q[0] - axis), abs(q[-1] - axis)))
            left[k], right[k] = axis - run[0] + 0.5, run[-1] - axis + 0.5
    at = np.linspace(0, foot - top, ROWS + 1)
    out, low = [], int(0.25 * ROWS)
    for side in (left, right):
        v = np.array([np.median(side[int(p):max(int(p) + 1, int(q))]) for p, q in zip(at[:-1], at[1:])])[::-1]
        v = np.array([np.median(v[max(0, k - 2):k + 3]) for k in range(ROWS)])
        body = float(np.median(v[int(0.2 * ROWS):int(0.45 * ROWS)]))
        v[:low] = np.maximum(v[:low], body)            # what stands before its foot does not make it narrower
        out.append((v, body))
    wider = [float(np.median(v[:low // 3])) > 1.08 * body for v, body in out]
    for (v, body), this, other in zip(out, wider, wider[::-1]):
        if this and not other:                         # on one side alone: another building beside it
            v[:low] = np.minimum(v[:low], body)
    out = [v for v, _ in out]
    return {"left": out[0], "right": out[1], "axis": a + axis, "top": top, "foot": foot}


def cut(v: np.ndarray, sloped: bool = True, off: float = OFF, part: float = PART, least: int | None = None, along: np.ndarray | None = None) -> list:
    """A line of heights cut into straight stretches: [(first, past the last, value at its foot, value at its head)]; without
    `sloped` each of one value. The cheapest way to stay within about `off` of it with few stretches, each also of one colour
    where `along` gives the colour at each height (in units of what a stretch may be off by)."""
    n = len(v)
    least = least or max(2, int(round(SHORT * n)))
    x = np.arange(n, dtype=float)
    sums = [np.concatenate([[0.0], np.cumsum(q)]) for q in (np.ones(n), x, x * x, v, x * v, v * v)]
    tint = [(np.concatenate([[0.0], np.cumsum(c)]), np.concatenate([[0.0], np.cumsum(c * c)])) for c in (along.T if along is not None else ())]

    def fit(i, j):
        m, sx, sxx, sy, sxy, syy = (s[j] - s[i] for s in sums)
        vx = sxx - sx * sx / m
        slope = (sxy - sx * sy / m) / vx if sloped and vx > 0 else 0.0
        return max(0.0, syy - sy * sy / m - slope * slope * vx), slope, (sy - slope * sx) / m
    best, back = np.full(n + 1, np.inf), np.zeros(n + 1, int)
    best[0] = -part
    for j in range(least, n + 1):
        for i in range(0, j - least + 1):
            if np.isfinite(best[i]):
                c = best[i] + part + fit(i, j)[0] / off ** 2 + sum(max(0.0, q[j] - q[i] - (s[j] - s[i]) ** 2 / (j - i)) for s, q in tint)
                if c < best[j]:
                    best[j], back[j] = c, i
    out, j = [], n
    while j > 0:
        i = int(back[j])
        _, slope, at = fit(i, j)
        out.append((i, j, at + slope * i, at + slope * (j - 1)))
        j = i
    return out[::-1]


def steps(v: np.ndarray) -> list:
    """Where one side of a tower steps in, from the ground up: [[share of the height, half width], ...]."""
    v = np.minimum.accumulate(v)
    return [[round(i / len(v), 4), round(float(a), 4)] for i, _, a, _ in cut(v, False, 0.012, 6.0)]


def _slots(dark: np.ndarray) -> dict | None:
    """The upright openings side by side in a stage, from which of its pixels are dark: how many, how wide each is (a share of
    the stage), and the lowest and the highest they reach."""
    h, w = dark.shape
    if h < 6 or w < 12:
        return None
    best = None
    for lo in np.arange(0.0, 0.75, 0.08):              # the rows where the most of them stand side by side
        band = dark[int(lo * h):max(int(lo * h) + 3, int((lo + 0.25) * h))].mean(0) > 0.55
        edge = np.flatnonzero(np.diff(np.concatenate([[0], band.astype(int), [0]])))
        runs = [(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a >= max(2, 0.02 * w) and a > 0.04 * w and b < 0.96 * w]
        if len(runs) >= 3:                             # those as wide as most of them
            most = float(np.median([b - a for a, b in runs]))
            runs = [(a, b) for a, b in runs if 0.5 * most <= b - a <= 1.7 * most]
        if len(runs) >= 3 and (best is None or len(runs) > best["n"]):
            wide = [b - a for a, b in runs]
            if max(wide) <= 2.5 * min(wide):
                cols = np.concatenate([np.arange(a, b) for a, b in runs])
                tall = np.flatnonzero(dark[:, cols].mean(1) > 0.5)
                best = {"n": len(runs), "wide": round(float(np.median(wide)) / w, 3),
                        "from": round(1 - (tall.max() + 1) / h, 2), "to": round(1 - tall.min() / h, 2),
                        "span": [round(runs[0][0] / w, 3), round(runs[-1][1] / w, 3)]}
    return best


def _ledges(light: np.ndarray) -> list:
    """The heights (shares of the stage, from its foot) of the lines that run right across a wall: ledges and bands."""
    h, w = light.shape
    if h < 30 or w < 12:
        return []
    g = np.abs(np.diff(light, axis=0))
    line = np.quantile(g, 0.4, axis=1)                 # most of the width changes there at once
    line = np.convolve(line, np.ones(3) / 3, "same")
    far = max(4, int(0.05 * h))
    floor = np.median(line) + 3.0 * (np.median(np.abs(line - np.median(line))) + 0.2)
    out = []
    for y in np.argsort(-line):
        if line[y] < floor or len(out) >= 8:
            break
        if far < y < h - far and all(abs(y - q) > far for q in out):
            out.append(int(y))
    return sorted(round(1 - y / h, 3) for y in out)


def _ribs(light: np.ndarray) -> int:
    """How many upright lines a wall has side by side (0: none that repeat)."""
    from .grid import _repeat
    h, w = light.shape
    if h < 20 or w < 24:
        return 0
    period, alike = _repeat(light.T, max(3, w // 40), w // 4)
    return int(round(w / period)) if alike >= 0.35 and period else 0


def read(rgb: np.ndarray, mask: np.ndarray, labels: np.ndarray | None, wall, base: dict | None = None) -> dict | None:
    """A tower's stages from the ground up: {"slim": its height over the width of its shaft, "stages": [{"from", "to": shares of
    its height, "wide": [at its foot, at its head] as shares of the shaft's, "lab", "dark": its openings, "ledges", "ribs"}],
    "left", "right": each side's steps, "clock": {"at", "r"}, "high": its height in pixels}. None for what is no tower.
    `base`: the wide base it stands on (`podium.read`), which is no part of its outline."""
    from .segment import lab_colours
    lab = lab_colours(rgb.astype(float))
    mask = sharpen(lab, mask, labels)
    line = outline(mask, wall)
    if line is None:
        return None
    high = line["foot"] - line["top"]
    k, clear = 0, line["foot"]                         # how many of the heights a base hides, and where in the photo it ends
    if base:                                           # as wide behind it as just above it
        clear = line["foot"] - int(np.ceil(1.1 * base["tiers"][-1][1]))
        k = min(ROWS // 3, int(np.ceil(ROWS * (line["foot"] - clear) / high)) + 2)
        for side in ("left", "right"):
            line[side][:k] = np.minimum(line[side][:k], line[side][k])
    both = line["left"] + line["right"]
    shaft = float(np.median(both[int(0.1 * ROWS):int(0.4 * ROWS)]))
    if high < SLIM * shaft or shaft < 12:
        return None
    hue = np.zeros((ROWS, 2))                          # the colour of its wall at each height: how blue to yellow, how light
    for q in range(ROWS):
        y1, y0 = line["foot"] - q * high / ROWS, line["foot"] - (q + 1) * high / ROWS
        half = 0.8 * min(line["left"][q], line["right"][q])
        row = lab[int(y0):max(int(y0) + 1, int(np.ceil(y1))), max(0, int(line["axis"] - half)):int(line["axis"] + half) + 1].reshape(-1, 3)
        if not len(row):                               # its axis runs out of the photo there
            hue[q] = hue[q - 1] if q else (0.0, 50.0)
            continue
        row = row[row[:, 0] >= np.quantile(row[:, 0], 0.5)]
        hue[q] = np.median(row[:, 2]), np.median(row[:, 0])
    hue[:k] = hue[k]
    hue = np.array([np.median(hue[max(0, q - 1):q + 2], 0) for q in range(ROWS)])
    out = []
    for i, j, a, b in cut(both / shaft, along=hue / HUE):
        y1, y0 = line["foot"] - i * high / ROWS, line["foot"] - j * high / ROWS
        half = 0.5 * min(max(a, 0.02), max(b, 0.02)) * shaft
        mid = line["axis"] + (np.median(line["right"][i:j]) - np.median(line["left"][i:j])) / 2
        ya, yb, xa, xb = int(y0), max(int(y0) + 1, min(clear, int(y1))), int(mid - 0.9 * half), int(np.ceil(mid + 0.9 * half)) + 1
        box = lab[ya:yb, max(0, xa):xb]
        keep = mask[ya:yb, max(0, xa):xb]
        st = {"from": round(i / ROWS, 4), "to": round(j / ROWS, 4), "wide": [round(max(0.0, float(a)), 3), round(max(0.0, float(b)), 3)]}
        if keep.sum() >= 8:
            px = box[keep]
            light = px[px[:, 0] >= np.quantile(px[:, 0], 0.4)]       # its wall, without its openings and their shade
            st["lab"] = [round(float(q), 1) for q in np.median(light, 0)]
            st["glint"], st["shade"] = ([round(float(q), 1) for q in np.median(px[t], 0)] for t in
                                        (px[:, 0] >= np.quantile(px[:, 0], 0.75), px[:, 0] <= np.quantile(px[:, 0], 0.4)))
            st["dark"] = _slots((box[..., 0] < st["lab"][0] - 28) & keep)
            if box.shape[0] >= 0.1 * high:
                st["ledges"], st["ribs"] = _ledges(box[..., 0]), _ribs(box[int(0.25 * len(box)):int(0.75 * len(box)), :, 0])
        out.append(st)
    got = {"slim": round(high / shaft, 2), "high": int(high), "stages": out, "left": steps(line["left"] / shaft), "right": steps(line["right"] / shaft)}
    got["belts"] = [q for q in _belts(rgb, mask, line) if q * high > line["foot"] - clear] if winged(got) else []
    if labels is not None:
        seen = labels == CLOCK
        x = np.arange(mask.shape[1])
        seen = seen & (np.abs(x - line["axis"]) < 0.7 * shaft)[None]
        ys, xs = np.nonzero(seen)
        if len(ys) >= 30:
            r = min(np.ptp(np.quantile(xs, [0.01, 0.99])), np.ptp(np.quantile(ys, [0.01, 0.99]))) / 2
            if 0.08 * shaft < r < 0.6 * shaft:
                yc, xc = (np.quantile(ys, 0.01) + np.quantile(ys, 0.99)) / 2, (np.quantile(xs, 0.01) + np.quantile(xs, 0.99)) / 2
                yy, xx = np.mgrid[int(yc - 1.08 * r):int(yc + 1.08 * r) + 1, int(xc - 1.08 * r):int(xc + 1.08 * r) + 1]
                spare = np.hypot(yy - yc, xx - xc) > 1.12 * r          # the corners of the panel it is set in
                ring = lab[np.clip(yy, 0, len(lab) - 1), np.clip(xx, 0, lab.shape[1] - 1)][spare]
                hue = np.median(ring[ring[:, 0] >= np.quantile(ring[:, 0], 0.4)], 0)
                got["clock"] = {"panel": [round(float(q), 1) for q in hue], "gilt": bool(hue[2] > 14 and np.quantile(ring[:, 0], 0.3) < 45), "at": round(float(line["foot"] - (np.quantile(ys, 0.01) + np.quantile(ys, 0.99)) / 2) / high, 4), "r": round(float(r / shaft), 3)}
    return got


# --- the building from its stages -----------------------------------------------------------

ZONES = 4                    # stretches of a glass tower's height with a colour of their own
HIGH = 250                   # blocks: how high a tower is built at most
WIDE = 31                    # ... and how wide its shaft
GILT, GILDED = "gold_block", "dark_oak_planks"        # a gilded part, and what its gold stands on
NOT = ("lighthouse", "pagoda", "windmill", "water_tower", "silo", "castle")      # built from parts of their own
LINES = ("smooth_stone", "clay", "polished_diorite", "iron_block", "smooth_quartz")      # what frames a glass wall
RIBBED = ("gothic", "gothic_revival", "victorian", "medieval")


def _belts(rgb: np.ndarray, mask: np.ndarray, line: dict) -> list:
    """The heights (shares of the whole) of the darker bands that run round a glass tower (its machine floors)."""
    from .segment import lab_colours
    high = line["foot"] - line["top"]
    half = max(3, int(0.12 * high / 10))
    a, b = int(line["axis"]) - half, int(line["axis"]) + half
    light = lab_colours(rgb[line["top"]:line["foot"], a:b].astype(float))[..., 0]
    v = np.median(light, axis=1)
    n = max(9, int(0.06 * high)) | 1
    pad = np.pad(v, n // 2, mode="edge")
    low = v - np.array([np.median(pad[k:k + n]) for k in range(len(v))])
    out, k = [], 0
    while k < len(low):
        if low[k] < -5:
            e = k
            while e < len(low) and low[e] < -3:
                e += 1
            if e - k >= max(2, 0.004 * high) and e - k <= 0.04 * high:
                out.append(round(1 - (k + e) / 2 / high, 4))
            k = e
        k += 1
    return out[::-1]


def winged(got: dict) -> bool:
    """Whether a tower's two sides step in by turns, many times: wings round a core, each ending at its own height."""
    at = [[h for (h, v), (_, was) in zip(got[side][1:], got[side]) if was - v >= 0.04] for side in ("left", "right")]
    alone = sorted((h, k) for k in (0, 1) for h in at[k] if all(abs(h - q) > 0.025 for q in at[1 - k]))
    return len(alone) >= 5 and sum(a[1] != b[1] for a, b in zip(alone, alone[1:])) >= 3


def staged(got: dict | None, kind: str) -> bool:
    """Whether a tower is built from its stages: one that stands by itself, and is more than a shaft under a roof."""
    if not got or kind in NOT:
        return False
    if winged(got):
        return True
    walls = [s for s in got["stages"] if s["wide"][0] >= 0.25 and s["to"] - s["from"] >= 0.02]
    ups = sum(b["wide"][0] - a["wide"][1] > 0.05 for a, b in zip(walls, walls[1:]))
    return kind not in ("skyscraper", "office", "hotel", "apartment") and len(walls) >= 4 and (
        bool(got.get("clock")) or ups > 0) and got["stages"][-1]["wide"][1] < 0.2


def put(form: dict, kind: str, blocks: list, rgb: np.ndarray, mask: np.ndarray, labels: np.ndarray, base: dict | None = None) -> bool:
    """A reading's form with the stages of its tower (`form["stages"]`) where the building is one that stands by itself, or on a
    wide `base` of its own (`podium`)."""
    if not blocks:
        return False
    b = max(blocks, key=lambda q: (q["wall"][3] - q["wall"][1]) / max(1e-3, q["wall"][2] - q["wall"][0]))
    w, wide = mask.shape[1], b["wall"][2] - b["wall"][0]
    beside = mask.copy()
    beside[:, max(0, int((b["wall"][0] - 0.3 * wide) * w)):int((b["wall"][2] + 0.3 * wide) * w) + 1] = False
    if beside.sum() > 0.12 * mask.sum():
        return False
    got = read(rgb, mask, labels, b["wall"], base)
    if not staged(got, kind):
        return False
    form["stages"] = got
    return True


def _odd(v: float) -> int:
    return max(1, 2 * int(v / 2) + 1)


def _block(tables, lab, word=None, default=None, exact: bool = False) -> str:
    from .materials import match
    return match(tables, word, tuple(lab) if lab else None, default, exact)


def compose(form: dict, style: str, kind: str, colours: dict | None) -> dict:
    """The blueprint of a tower that stands by itself, from `form["stages"]` (`read`)."""
    from .compose import palette
    got = form["stages"]
    mats = palette(form, style, None, colours, kind)
    bp = (_wings if winged(got) else _tower)(got, form, style, mats)
    base = form.get("podium") if isinstance(form.get("podium"), dict) else {}
    if base.get("tiers") and got.get("high"):
        from .materials import WALLS
        from .podium import put_under
        main, said = bp["masses"][0], form.get("wall") if isinstance(form.get("wall"), dict) else {}
        scale = (HIGH if winged(got) else round(main["w"] * got["slim"])) / got["high"]
        put_under(bp, main, base, scale, scale, bp["materials"].get("wall") or mats["wall"], WALLS.get(str(said.get("material")).lower(), WALLS["stone"]),
                  main["storey_h"])
    bp.update(name=str(form.get("name") or "tower"), materials={**mats, **bp["materials"]})
    bp["meta"] = {"style": style, "kind": kind, "conflicts": [], "staged": True}
    return bp


def _plain(side: list, least: float) -> list:
    """One side's steps without those that take it in by less than `least` or stand on each other's heels."""
    out = [side[0]]
    for h, v in side[1:]:
        if v < 1.5 * least or out[-1][1] - v >= least:
            if len(out) > 1 and h - out[-1][0] < 0.025:
                out[-1] = [out[-1][0], v]
            else:
                out.append([h, v])
    return out


def _panes(mean) -> list:
    """The three or four rows (a lighter line, glass, and one or two more of either) that together look like a glass wall's
    `mean` colour from afar."""
    from .materials import WALLS, block_lab
    lab = {b: np.array(block_lab(b)) for b in (*WALLS["glass"], *LINES)}
    rows = [(line, g, over) for g in WALLS["glass"] for line in LINES for over in (g, "clay", line)
            if 12 <= lab[line][0] - lab[g][0] <= 50 and lab[g][0] > 25 and max(lab[line][2], lab[g][2]) < mean[2] + 14]
    rows += [(line, g, pale, last) for line, g, over in rows if over == g for pale in WALLS["glass"] if pale not in (g, "glass") and lab[pale][0] > 60 and lab[pale][2] < mean[2] + 14
             for last in (g, line)]

    def off(q):
        d = sum(lab[b] for b in q) / len(q) - np.array(mean)
        return float(np.hypot(0.7 * d[0], np.hypot(0.6 * d[1], d[2])))
    return list(min(rows, key=off))


def _wings(got: dict, form: dict, style: str, mats: dict) -> dict:
    """Three round-ended wings round a core, the left and the right one as high as the photo has them, the front one between."""
    shaft = HIGH / got["slim"]
    rows = lambda h: int(round(h * HIGH))              # noqa: E731
    arm = max(2, round(0.24 * got["left"][0][1] * shaft))
    out = lambda half, a: half * shaft if half * shaft <= a else (half * shaft - a) / 0.866 + a      # noqa: E731

    def at(side, h):
        return [v for q, v in got[side] if q <= h][-1]
    got = dict(got, **{s: _plain(got[s], 2.0 / shaft) for s in ("left", "right")})
    turns = sorted({h for side in ("left", "right") for h, _ in got[side]})
    front = [(a + b) / 2 for a, b in zip(turns, turns[1:])][1::2]
    steps_, now = [], got["left"][0][1]
    for h in sorted({*turns, *front}):
        if h in front:
            now = (at("left", h) + at("right", h)) / 2
        tube = max(1, min(arm, round(min(at("right", h), at("left", h)) * shaft)))      # the wings get thinner with it
        r = [max(0.5, round(2 * out(v, tube)) / 2 - 0.5) for v in (now, at("right", h), at("left", h))]
        if not steps_ or r != steps_[-1][1]:
            steps_.append([rows(h), r, tube])
    top = next((k for k, (_, r, _) in enumerate(steps_) if max(r) < 1), len(steps_))
    walls = steps_[top][0] if top < len(steps_) else HIGH
    first = steps_[0][1]
    longest = max(first)
    w = 2 * int(np.ceil((longest - arm) * 0.866 + arm)) + 1
    mass = {"id": "p0", "x": 0, "z": 0, "w": w, "d": int(np.ceil(longest * 1.5 + 0.5 * arm)) + 1, "walls": walls, "storey_h": 3, "floors": [0],
            "shape": "tripod", "arm": arm, "setbacks": steps_[:top], "decor": ["floor_lines"], "corner_trim": False,
            "belts": sorted({rows(h) + k for h in got.get("belts") or [] for k in (0, 1, 2)}),
            "roof": {"type": "flat", "overhang": 0, "parapet": 0}}
    panes = []
    for k in range(ZONES):                             # its colour changes with the height: the sky in its glass
        part = [(max(0.0, min(s["to"], (k + 1) / ZONES) - max(s["from"], k / ZONES, 0.06)), s) for s in got["stages"] if s.get("lab")]
        if sum(q for q, _ in part) > 0:
            mean = [np.average([s[of][c] for _, s in part], weights=[q for q, _ in part]) for of, c in (("lab", 0), ("shade", 0), ("shade", 1), ("shade", 2))]
            rows_ = _panes([float(mean[0] + mean[1]) / 2, float(mean[2]), 1.5 * float(mean[3])])          # as light as the wall, as blue as its glass
            if not panes or rows_ != panes[-1][1]:
                panes.append([rows(k / ZONES) // len(rows_) * len(rows_), rows_])
    own = {"wall_base": "polished_andesite", "railing": "pale_oak_planks"}
    if panes:
        mass["panes"] = panes
        own.update(window=panes[0][1][1], wall=panes[0][1][1], trim="smooth_stone", cap="smooth_stone")
    return {"materials": own, "masses": [mass], "openings": [],
            "features": [{"kind": "finial", "mass": "p0", "h": max(4, HIGH - walls), "rings": False}]}


def _tower(got: dict, form: dict, style: str, mats: dict) -> dict:
    """A tower's stages one on the other: walls that go straight up, and slopes between them."""
    from .materials import ROOFS, WALLS
    from .spec import shape_ok
    W = _odd(min(WIDE, HIGH / got["slim"]) - 1)
    H = int(round(W * got["slim"]))
    levels = []
    for s in got["stages"]:
        if got.get("clock") and s["from"] <= got["clock"]["at"] < s["to"]:
            s = dict(s, lab=None, glint=None)          # its dial's colour, not its wall's
        a, b = s["wide"][0] * W, s["wide"][1] * W
        y0, y1 = int(round(s["from"] * H)), int(round(s["to"] * H))
        if y1 <= y0:
            continue
        sloped = a - b >= max(3.0 if a > 8 else 1.5, SLOPE * a)
        lv = {"glint": s.get("glint"), "shade": s.get("shade"), "y": y0, "h": y1 - y0, "a": _odd(a) if sloped else _odd((a + b) / 2), "b": _odd(b), "sloped": sloped, "wide": max(a, b), "lab": s.get("lab"),
              "ledges": [y0 + int(round(q * (y1 - y0))) for q in s.get("ledges") or []], "ribs": s.get("ribs") or 0, "dark": []}
        if s.get("dark"):
            lv["dark"] = [dict(s["dark"], y=y0 + int(round(s["dark"]["from"] * (y1 - y0))), top=y0 + int(round(s["dark"]["to"] * (y1 - y0))))]
        was = levels[-1] if levels else None
        alike = not (was and was["lab"] and lv["lab"]) or np.hypot(was["lab"][1] - lv["lab"][1], was["lab"][2] - lv["lab"][2]) <= 14
        if was and not sloped and not was["sloped"] and abs(was["a"] - lv["a"]) <= 2 and (was["a"] > W + 1) == (lv["a"] > W + 1) and alike:
            if lv["h"] > was["h"]:
                was.update(a=lv["a"], lab=lv["lab"])
            was["h"] += lv["h"]
            was["ledges"] += lv["ledges"]
            was["dark"] += lv["dark"]
            was["ribs"] = max(was["ribs"], lv["ribs"])
        else:
            levels.append(lv)
    tip, thick = 0, 0                                  # its mast, and how much of it is wider than a post
    while len(levels) > 1 and levels[-1]["wide"] <= 2.6:
        tip += levels[-1]["h"]
        thick = thick + levels[-1]["h"] if levels[-1]["wide"] >= 1.5 else 0
        levels.pop()
    thick = min(thick, tip // 2)
    ribbed = style in RIBBED or max(v["ribs"] for v in levels) >= 5
    said = form.get("wall") if isinstance(form.get("wall"), dict) else {}
    table = WALLS.get(str(said.get("material")).lower(), WALLS["stone"])
    masses, openings, features = [], [], []
    if str(form.get("trim_colour") or "").lower() == str(said.get("colour") or "").lower():
        mats["trim"] = None                            # its trim is its wall's stone
    trunk = max((v for v in levels if not v["sloped"]), key=lambda v: v["h"])
    if trunk["lab"]:                                   # its shaft is its wall: in the shaft's own colour
        mats["wall"] = _block(table, trunk["lab"], said.get("colour"), exact=True)
    mats["trim"] = mats["trim"] or mats["wall"]
    gilt = bool((got.get("clock") or {}).get("gilt"))
    if gilt:
        mats["railing"] = "bamboo_planks"              # its finials are gilded
    slate = _block(ROOFS, next((v["lab"] for v in levels if v["sloped"] and v["lab"]), None), form.get("roof_colour"), mats["roof"])
    for was, v in zip(levels, levels[1:]):             # a roof covers the whole of what it stands on
        if v["sloped"] and not was["sloped"] and 0.6 * was["a"] <= v["a"] < was["a"]:
            v["a"] = max(v["a"], was["a"] - 2)
    for k, v in enumerate(levels):
        mid, w, h = "p0" if k == 0 else f"stage{k}", v["a"], v["h"]
        x = (W - w) // 2
        block = mats["wall"]
        if v["sloped"]:
            block = _block(ROOFS, v["lab"], form.get("roof_colour"), mats["roof"])
        else:
            other = v["lab"] and trunk["lab"] and np.hypot(v["lab"][1] - trunk["lab"][1], v["lab"][2] - trunk["lab"][2]) > 12
            crest = other and h <= 0.05 * H and v["lab"][0] < trunk["lab"][0] - 12 and k > 0      # the dark ironwork at the foot of a roof
            gold = gilt and k > 0 and v["glint"] and v["glint"][2] > 24 and v["glint"][1] < 1.0 and trunk["glint"][1] - v["glint"][1] > 4
            block = _block(ROOFS, v["shade"], "dark grey", exact=True) if crest else _block(table, v["lab"], exact=True) if other else block
            if crest:
                features.append({"kind": "relief", "mass": mid, "side": "all", "w": 0, "y": h - 1, "h": 1, "out": 1, "material": block})
                features.append({"kind": "relief", "mass": mid, "side": "all", "u": -1, "w": 1, "every": 2, "times": (w + 3) // 2, "y": h, "h": 1, "out": 1,
                                 "shape": "fence", "material": mats["railing"]})
                if gilt:                               # shields and flowers along it
                    features.append({"kind": "relief", "mass": mid, "side": "all", "u": 1, "w": 1, "every": 2, "y": max(1, h // 2), "h": 1, "out": 0,
                                     "material": GILT})
        m = {"id": mid, "x": x, "z": x, "w": w, "d": w, "y": v["y"], "walls": h, "storey_h": max(4, min(12, h)), "floors": [0],
             "corner_trim": False, "materials": {"wall": block, "wall_base": block if k else mats["wall_base"]},
             "roof": {"type": "flat", "overhang": 0, "parapet": 0}}
        if v["sloped"]:
            m.update(taper=min((w - min(w, v["b"])) // 2, max(0, (w - 3) // 2)), slope=True)
        masses.append(m)
        if v["sloped"]:
            if ribbed and h >= 6:                      # small windows in the slope, standing out of it, fewer in each row up
                big = w >= 17 and v["b"] >= 9
                rise = max(4, h // 2) if big else max(3, h // 4)
                for i, j in enumerate(range(1, h - 3, rise)):
                    at = w - 2 * round(m["taper"] * j / h)
                    n = max(1, at // 6 if big else at // 4)
                    if at >= (7 if big else 5):
                        features.append({"kind": "lucarnes", "mass": mid, "side": "all", "y": j, "n": n, "w": 3 if big else 1, "h": 2,
                                         "material": GILT if gilt and not big else mats["trim"], "tip": mats["railing"] if gilt else None})
            continue
        if crest:
            continue
        over = levels[k + 1] if k + 1 < len(levels) else None
        lines = [y - v["y"] for y in sorted(v["ledges"])]
        clock = got.get("clock")
        cy = int(round(clock["at"] * H)) - v["y"] if clock else -1
        cr = int(round(clock["r"] * W)) if clock else 0
        here = clock is not None and cr >= 3 and 0 <= cy < h
        slot = [d for d in v["dark"] if d["top"] - d["y"] >= 3 and not (here and d["y"] - v["y"] < cy + cr + 2 and d["top"] - v["y"] > cy - cr - 2)]
        if h >= 0.18 * H and ribbed and w >= 11:       # a ribbed shaft: corner piers, ribs between ledges, slits between them
            features.append({"kind": "relief", "mass": mid, "side": "all", "u": 0, "w": 3, "y": 0, "h": h, "out": 1, "every": w - 3, "times": 2,
                             "material": block})
            top = cy - cr - 3 if here else h
            features.append({"kind": "relief", "mass": mid, "side": "all", "u": 5, "w": 1, "y": 0, "h": max(4, top), "out": 1, "every": 4 if (w - 11) % 4 == 0 else 2,
                             "material": block})
            cuts = [0] + [q for q in lines if q < top] + [top]
            for lo, hi in zip(cuts, cuts[1:]):
                if hi - lo >= 9:
                    for side in ("south", "east", "north", "west"):
                        for u in range(7, w - 7, 4):
                            openings.append({"mass": mid, "side": side, "kind": "window", "u": u, "y": lo + 3 + (hi - lo) // 8, "w": 1,
                                             "h": max(3, int(0.6 * (hi - lo))), "sill": False, "frame": False})
        for q in lines:                                # a ledge that runs round it, casting a line of shade
            features.append({"kind": "relief", "mass": mid, "side": "all", "w": 0, "y": q, "h": 2, "out": 1, "material": block})
            features.append({"kind": "relief", "mass": mid, "side": "all", "w": 0, "y": q + 1, "h": 1, "out": 2, "shape": "slab_bottom", "material": block})
        if slot:                                       # a row of tall openings side by side, as many as it has
            low, high = max(1, min(d["y"] for d in slot) - v["y"]), min(h - 2, max(d["top"] for d in slot) - v["y"])
            pier = 2 if w < 21 else 3
            n = min(max(d["n"] for d in slot), (w - 2 * pier + 1) // 2)
            ow = max(1, min(3, (w - 2 * pier + 1) // max(1, n) - 1))
            spare = w - 2 * pier - (n * (ow + 1) - 1)
            if n >= 2 and high - low >= 3:
                wide = [ow] * n
                if spare % 2 and n % 2:                # the middle one a block wider, so that both halves are the same
                    wide[n // 2] += 1
                elif spare % 2 and n > 2:
                    n, wide = n - 1, [ow] * (n - 1)
                u = (w - sum(wide) - (n - 1)) // 2
                for q in wide:
                    for side in ("south", "east", "north", "west"):
                        openings.append({"mass": mid, "side": side, "kind": "window", "style": "lancet" if ribbed else "arched", "u": u, "y": low, "w": q,
                                         "h": high - low, "sill": False, "frame": False})
                    u += q + 1
                m["materials"]["window"] = "black_stained_glass"       # they are open, and dark inside
                if gold:                               # gilded between its openings, stone on its corners, its foot and its head
                    m["materials"]["wall"] = GILT
                    for a, b in ((0, low), (high, h)):
                        features.append({"kind": "relief", "mass": mid, "side": "all", "w": 0, "y": a, "h": b - a, "out": 0, "material": block})
                    features.append({"kind": "relief", "mass": mid, "side": "all", "u": 0, "w": 1, "y": 0, "h": h, "out": 1, "every": w - 1, "times": 2,
                                     "material": block})
        if here:
            features.append({"kind": "clock", "grand": True, "mass": mid, "side": "all", "r": cr, "j": cy, "t": -1, "out": 1,
                             "surround": GILT if gilt else mats["trim"], "corner": GILDED if gilt else None})
        if over and over["a"] > w:                     # brackets under a stage that stands out
            features.append({"kind": "relief", "mass": mid, "side": "all", "w": 0, "y": h - 1, "h": 1, "out": 1, "shape": "bracket", "material": block})
        if over is None or over["a"] <= w - 2 or over["sloped"]:
            features.append({"kind": "relief", "mass": mid, "side": "all", "w": 0, "y": h - 1, "h": 1, "out": 1, "material": mats["trim"]})
            if ribbed and w >= 9:
                features.append({"kind": "pinnacles", "mass": mid, "h": max(4, round(0.28 * w)), "w": 2 if w >= 19 else 1, "y": h, "out": 0, "material": block,
                                 "tip": mats["railing"] if shape_ok("fence", mats["railing"]) else None})
    if tip:
        from .materials import block_lab
        from .monument import RAILS
        spire = min(RAILS, key=lambda b: np.linalg.norm(np.array(block_lab(b)) - np.array(block_lab(slate))))
        features.append({"kind": "finial", "mass": masses[-1]["id"], "h": tip, "rings": not ribbed, "cross": ribbed, "solid": thick // 2, "foot": thick - thick // 2,
                         "material": spire})
    return {"materials": {k: mats[k] for k in ("wall", "trim", "railing")}, "masses": masses, "openings": openings, "features": features}
