"""Windows, doors and garage doors where the photo has them. `place_openings` looks at each of the
vision model's boxes through the photo's camera and puts it on the build's wall it covers.
Without boxes in the building's frame, `place_openings_3d` uses where MapAnything's points put
them (`measure.opening_positions`: the wall, how far along it and how high up it, as fractions).
Both snap to whole blocks at the heights a builder would use. The openings compose spread evenly
by count are replaced on every wall the photo shows; the walls it does not show keep theirs. What
cannot be placed (no wall there, a clash) is reported; garage doors that do not fit a side wall
make it longer rather than being dropped.

`fractions` gives a build's openings in the same terms, for the scores (`score.match3d`).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .spec import load, wall_rows

def extents(bp: dict, b: dict) -> dict:
    """The build's box as the photo's fractions see it: x across the front, the front and
    back faces, the foot (the lowest mass's base) and the top (roofs and chimneys included)."""
    ms = bp["masses"]
    return {"x0": min(m["x"] for m in ms), "x1": max(m["x"] + m["w"] for m in ms),
            "front": max(m["z"] + m["d"] for m in ms), "back": min(m["z"] for m in ms),
            "foot": min(m["y"] for m in ms), "top": b["origin"][1] + b["dims"][1]}


def _column(b: dict, k: int, m: dict, side: str, t: float) -> tuple:
    """(foot, top) in world rows of a mass's wall column at t (wall units along the wall from
    its left end seen from outside): the mass's foot, and the top of the mass's own blocks in
    the wall's plane there (its eave, or the gable's edge on a gable end)."""
    length = m["w"] if side in ("south", "north") else m["d"]
    ti = int(min(length - 1, max(0, math.floor(t))))
    x, z = {"south": (m["x"] + ti, m["z"] + m["d"] - 1), "north": (m["x"] + m["w"] - 1 - ti, m["z"]),
            "east": (m["x"] + m["w"] - 1, m["z"] + m["d"] - 1 - ti), "west": (m["x"], m["z"] + ti)}[side]
    ox, oy, oz = b["origin"]
    xi, zi = x - ox, z - oz
    top = m["y"] + wall_rows(m)
    if 0 <= xi < b["dims"][0] and 0 <= zi < b["dims"][2]:
        ys = np.nonzero(b["part"][xi, :, zi] == k + 1)[0]
        if len(ys):
            top = max(top, oy + int(ys.max()) + 1)
    return m["y"], top


def _wall_top(b: dict, k: int, m: dict, side: str, t: float) -> tuple:
    """(foot, top) the opening's height is measured against, as `measure` measures the
    photo's: across the front its column's top, on a side wall the eave (the lower of its two
    ends' tops)."""
    if side == "south":
        return _column(b, k, m, side, t)
    length = m["w"] if side == "north" else m["d"]
    ends = [_column(b, k, m, side, u) for u in (0.5, length - 0.5)]
    return m["y"], min(e[1] for e in ends)


def _shown(bp: dict, side_seen: str | None) -> set:
    """(mass id, side) of the walls a photo from the front (and `side_seen`) shows: the front
    walls and that side's walls not wholly behind another mass."""
    ms = [m for m in bp["masses"] if m.get("shape", "box") == "box" and not m.get("open")]
    out = set()
    for m in ms:
        ahead = [o for o in ms if o is not m and o["z"] + o["d"] > m["z"] + m["d"]]
        cover = sum(max(0, min(o["x"] + o["w"], m["x"] + m["w"]) - max(o["x"], m["x"])) for o in ahead)
        if cover < m["w"]:
            out.add((m["id"], "south"))
        for side, sign in (("east", 1), ("west", -1)):
            if side_seen != ("right" if side == "east" else "left"):
                continue
            edge = m["x"] + m["w"] if sign > 0 else m["x"]
            beyond = [o for o in ms if o is not m and sign * ((o["x"] + o["w"] if sign > 0 else o["x"]) - edge) > 0]
            cover = sum(max(0, min(o["z"] + o["d"], m["z"] + m["d"]) - max(o["z"], m["z"])) for o in beyond)
            if cover < m["d"]:
                out.add((m["id"], side))
    return out


GARAGE_RATIO = 0.85       # a door this wide for its height (the photo's metres), at the wall's foot: a garage door


def kind_of(o: dict, garages: bool = True) -> str:
    """window / door / garage for one of `measure.opening_positions`'s records. With
    `garages` False (the reading says the building has no garage doors: right on 46 of the 50
    test photos, where the boxes' labels put garage doors on 5 houses that have none, from
    basement windows and porch openings) a garage door's box is a door when it is tall and at
    the foot of its wall, else a window."""
    label = str(o.get("label") or "window").lower()
    bottom = float(o.get("up_wall", o["up"])) - float(o.get("h_wall", o["h"])) / 2.0
    w_m, h_m = float(o.get("w_m", 0.0)), max(float(o.get("h_m", 1.0)), 1e-6)
    if "garage" in label:
        if garages:
            return "garage"
        return "door" if h_m >= 1.4 * w_m and bottom <= 0.12 else "window"
    if label == "door":
        return "garage" if garages and w_m >= GARAGE_RATIO * h_m and bottom <= 0.12 else "door"
    return "window"


def once(boxes: list, size) -> list:
    """The boxes without the ones given twice: a door boxed as a garage door too is one or the other by its shape, a
    window and a door the door. `size`: the photo's, in pixels."""
    out = []
    for o in boxes or []:
        a = o["box"]
        for k, q in enumerate(out):
            b = q["box"]
            both = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            if both > 0.8 * ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both):
                kinds = {o["label"], q["label"]}
                wide = (a[2] - a[0]) * size[0] >= GARAGE_RATIO * (a[3] - a[1]) * size[1]
                label = ("garage_door" if wide else "door") if {"garage_door", "door"} <= kinds else "door" if "door" in kinds else q["label"]
                out[k] = dict(q, label=label)
                break
        else:
            out.append(o)
    return out


def _locate(o: dict, bp: dict, b: dict, e: dict):
    """(mass, side, t, width) of one of the photo's openings on the build: across the front on
    the mass there (of those it is not above, the one whose front is at its depth; one just
    past a mass's end is that mass's), on a side wall the outermost mass's; t and width in
    blocks along the wall. None when no mass is there."""
    W, D, H = e["x1"] - e["x0"], max(1, e["front"] - e["back"]), max(1, e["top"] - e["foot"])
    index = {m["id"]: k for k, m in enumerate(bp["masses"])}
    boxes = [m for m in bp["masses"] if m.get("shape", "box") == "box" and not m.get("open")]
    if not boxes:                                      # round towers (or posts) only: no flat wall to put it on
        return None
    y_global = e["foot"] + float(o["up"]) * H
    if o["wall"] == "front":
        x = e["x0"] + float(o["along"]) * W
        wb = float(o["w"]) * W
        z_target = e["front"] - float(o.get("into", 0.0)) * D
        options = []
        for m in boxes:
            if not (m["x"] - wb / 2 - 1 <= x <= m["x"] + m["w"] + wb / 2 + 1):
                continue
            half = min(wb / 2 + 1, m["w"] / 2)
            xc = min(max(x, m["x"] + half), m["x"] + m["w"] - half)
            under = y_global <= _column(b, index[m["id"]], m, "south", xc - m["x"])[1] + 1
            options.append(((not under, abs(xc - x) > 0.5, abs(m["z"] + m["d"] - z_target), -(m["z"] + m["d"])), m, xc))
        if not options:
            return None
        _, m, xc = min(options, key=lambda t: t[0])
        return m, "south", xc - m["x"], wb
    side = "east" if o["wall"] == "right" else "west"
    sign = 1 if side == "east" else -1
    edge = max(sign * (m["x"] + (m["w"] if sign > 0 else 0)) for m in boxes)
    m = max((m for m in boxes if sign * (m["x"] + (m["w"] if sign > 0 else 0)) == edge), key=lambda m: m["z"] + m["d"])
    along = float(o.get("along_wall", o["along"]))
    t = along * m["d"] if side == "east" else (1.0 - along) * m["d"]
    return m, side, t, float(o.get("w_wall", o["w"])) * m["d"]


LEVEL_ROWS = 3            # a part's floor this many rows off what the doors say is moved


def levels(bp: dict, openings: list) -> dict:
    """{mass id: rows its floor should move} from where the photo's doors and garage doors
    stand (MapAnything places them in 3D): each mass's lowest door bottom against the
    entrance's mass's, as fractions of the building's height, in the build's rows; only where
    the build is LEVEL_ROWS or more off (an entrance has steps: a garage door on the same
    ground sits half a metre lower). A split level's garage doors stand well below the
    entrance, where a silhouette cannot tell (the photos' bushes and perspective)."""
    from .build import build
    bp = load(copy.deepcopy(bp))
    b = build(bp)
    e = extents(bp, b)
    H = max(1, e["top"] - e["foot"])
    bottoms, entrance = {}, None
    for o in openings or []:
        kind = kind_of(o)
        if kind not in ("door", "garage"):
            continue
        at = _locate(o, bp, b, e)
        if at is None:
            continue
        m = at[0]
        bottom = float(o["up"]) - float(o["h"]) / 2.0
        bottoms[m["id"]] = min(bottoms.get(m["id"], bottom), bottom)
        if kind == "door" and (entrance is None or bottom < entrance[1]):
            entrance = (m, bottom)
    if entrance is None:
        return {}
    ref, ref_bottom = entrance
    by_id = {m["id"]: m for m in bp["masses"]}
    out = {}
    for mid, bottom in bottoms.items():
        if mid == ref["id"]:
            continue
        want = (bottom - ref_bottom) * H                 # rows below (-) or above the entrance's floor
        have = by_id[mid]["y"] - ref["y"]
        if abs(want - have) >= LEVEL_ROWS:
            out[mid] = int(round(want - have))
    return out


def place_openings_3d(bp: dict, openings: list, side_seen: str | None = None, garages: bool = True) -> tuple:
    """(blueprint, notes): `bp` with the windows, doors and garage doors of the walls the photo
    shows taken from `openings` (`measure.opening_positions`), each where it is on its wall:
    across the front by its share of the building's width, on the mass that is there (the one
    whose front is at the opening's depth, of those it is not above), along a side wall by its
    share of that wall, and up by its share of its wall (`_wall_top`: foot to the eave, or to a
    front gable), so the roofs do not move it; then whole blocks at the heights a builder would use
    (`_snap`). Walls the photo shows no windows on keep compose's windows, walls it does not
    show keep all of compose's openings, and so do kinds the photo shows none of. `side_seen`
    ("left" / "right"): the side wall the photo shows; `garages`: whether the reading says the
    building has garage doors (`kind_of`). The notes list what was placed and what could not be
    (no wall there, clashes), for the conflicts report."""
    from .build import build
    bp = load(copy.deepcopy(bp))
    b = build(bp)
    e = extents(bp, b)
    index = {m["id"]: k for k, m in enumerate(bp["masses"])}
    new, lost = [], []
    for o in openings:
        kind = kind_of(o, garages)
        at = _locate(o, bp, b, e)
        if at is None:
            lost.append(f"{kind} on the {o['wall']} at {float(o['along']):.2f} of its length: no flat wall there")
            continue
        m, side, t, wb = at
        foot, top = _wall_top(b, index[m["id"]], m, side, t)
        up, hh = float(o.get("up_wall", o["up"])), float(o.get("h_wall", o["h"]))
        j = (foot - m["y"]) + up * (top - foot)
        hb = hh * (top - foot)
        length = m["w"] if side == "south" else m["d"]
        o_new = _snap(kind, m, side, t - wb / 2, t + wb / 2, j - hb / 2, j + hb / 2, length, wall_rows(m),
                      _look(bp, m["id"], side))
        if o_new:
            new.append(o_new)
        else:
            lost.append(f"{kind} on {m['id']}'s {side} wall at row {j:.0f}: above its walls (in the roof)")
    return _finish(bp, new, lost, side_seen)


def _sight(cam: dict) -> tuple:
    return tuple(sorted((k, float(v)) for k, v in cam.items() if isinstance(v, (int, float))))


def _rays(boxes: list, b: dict, cam: dict) -> list:
    """For each box (x0, y0, x1, y1 as fractions of the building's frame in the photo) a function
    of a point in it (0-1 across, 0-1 down) that gives (camera position, direction) in the build's
    world: the frame is the build's outline through `cam`, as the scores lay one over the other."""
    from . import camera
    seen, key = b.setdefault("sights", {}), _sight(cam)      # the build's outline through a camera, once
    if key not in seen:
        occ = b["shape"] > 0
        ax = camera.axes(cam, *camera.frame(occ))
        u, v, _ = camera.project(camera.surface_points(occ), ax)
        seen[key] = ax, float(u.min()), float(np.ptp(u)), float(v.max()), float(np.ptp(v))
    (pos, right, up, n), u0, du, v1, dv = seen[key]
    start = pos + np.array(b["origin"], float)

    def ray(box, s, t):
        fx, fy = box[0] + (box[2] - box[0]) * s, box[1] + (box[3] - box[1]) * t
        return start, right * (u0 + fx * du) + up * (v1 - fy * dv) - n
    return [lambda s, t, box=box: ray(box, s, t) for box in boxes]


def aligned(bp: dict, b: dict, cam: dict, spans: list | None):
    """A function that moves a box of the photo (fractions of the building's frame) to where the build shows the same
    spot through `cam`. The fitted camera and the build's sizes are never exact, so what is outlined at a wall's corner
    would land a few blocks off, or round the corner; `spans`, the front walls of parts p0, p1, ... as outlined on the
    photo, say where each wall really is (called with `whole` False, for an opening, it keeps the box's size): inside one a box keeps its place between the wall's ends, its foot and its
    eave, beyond the outermost ones (on a side wall) between the corner and the building's edge. Unchanged where a
    wall and its outline are too unlike to be one."""
    same = lambda box, whole=True: list(box)      # noqa: E731
    parts = {m["id"]: m for m in bp["masses"] if m.get("shape", "box") == "box" and not m.get("open")}
    if not spans or sum(m["id"][:1] == "p" and m["id"][1:].isdigit() for m in bp["masses"]) != len(spans):
        return same
    from . import camera
    _rays([], b, cam)                                  # (measures the build's outline through `cam`)
    (pos, right, up, n), u0, du, v1, dv = b["sights"][_sight(cam)]
    pairs = []
    for k, s in enumerate(spans):
        m = parts.get(f"p{k}")
        if m is None:
            continue
        ends = np.array([(x, m["y"] + j, m["z"] + m["d"]) for x in (m["x"], m["x"] + m["w"]) for j in (0, wall_rows(m))], float)
        u, v, _ = camera.project(ends - np.array(b["origin"], float), (pos, right, up, n))
        e = [(float(u.min()) - u0) / du, (v1 - float(v.max())) / dv, (float(u.max()) - u0) / du, (v1 - float(v.min())) / dv]
        size = [(e[q + 2] - e[q]) / max(1e-6, s[q + 2] - s[q]) for q in (0, 1)]
        if all(0.55 < r < 1.8 for r in size) and all(abs(e[q] + e[q + 2] - s[q] - s[q + 2]) < 0.4 for q in (0, 1)):
            pairs.append((s, e))
    if not pairs:
        return same
    pairs.sort(key=lambda p: p[0][0])

    highest = min(s[1] for s, _ in pairs)

    def move(box, whole=True):
        c = (box[0] + box[2]) / 2
        s, e = min(pairs, key=lambda p: max(p[0][0] - c, c - p[0][2], 0.0))
        across = lambda v: e[0] + (v - s[0]) * (e[2] - e[0]) / (s[2] - s[0])      # noqa: E731
        if c < s[0] and s is pairs[0][0] and s[0] > 0.02 and e[0] > 0.02:
            across = lambda v: v * e[0] / s[0]      # noqa: E731
        elif c > s[2] and s is pairs[-1][0] and s[2] < 0.98 and e[2] < 0.98:
            across = lambda v: 1.0 - (1.0 - v) * (1.0 - e[2]) / (1.0 - s[2])      # noqa: E731
        size = (e[3] - e[1]) / (s[3] - s[1])           # (above the highest eave: between it and the building's top)
        up = e[1] / s[1] if s[1] == highest and min(s[1], e[1]) > 0.05 else 1.0
        down = lambda v: e[1] + (v - s[1]) * (size if v > s[1] else up)      # noqa: E731
        got = [across(box[0]), down(box[1]), across(box[2]), down(box[3])]
        if whole:
            return got
        for q in (0, 1):                               # an opening keeps about its own size
            mid, half = (got[q] + got[q + 2]) / 2, (box[q + 2] - box[q]) / 2
            half *= min(1.15, max(0.85, (got[q + 2] - got[q]) / max(1e-6, 2 * half)))
            got[q], got[q + 2] = mid - half, mid + half
        return got
    return move


def _on_plane(at: tuple, m: dict, side: str) -> tuple | None:
    """(t along, rows up, distance) where a ray meets a wall's plane; None when it does not."""
    pos, d = at
    k = 2 if side == "south" else 0
    plane = {"south": m["z"] + m["d"], "east": m["x"] + m["w"], "west": m["x"]}[side]
    if m.get("shape", "box") in ("round", "octagon"):   # a curved wall is on average a little behind its box
        plane -= 0.15 * m["d"] * (-1 if side == "west" else 1)
    if abs(d[k]) < 1e-6 or (plane - pos[k]) / d[k] <= 0:
        return None
    far = (plane - pos[k]) / d[k]
    p = pos + d * far
    t = {"south": p[0] - m["x"], "east": m["z"] + m["d"] - p[2], "west": p[2] - m["z"]}[side]
    return float(t), float(p[1] - m["y"]), float(far)


def lander(bp: dict, b: dict, cam: dict):
    """A function that puts a box of the photo (fractions of the building's frame) on the build's
    walls as seen through `cam`: {"mass", "side", "t0", "t1" (along the wall), "j0", "j1" (rows up),
    "votes"} of the wall most of its nine sample points fall on, or None where no wall is."""
    index = {m["id"]: k for k, m in enumerate(bp["masses"])}
    sides = ("south", "west") if cam["yaw"] > 0 else ("south", "east")
    walls = [(m, s) for m in bp["masses"] if not m.get("open") for s in sides
             if s == "south" or m.get("shape", "box") == "box"]

    def land(box):
        ray, votes = _rays([box], b, cam)[0], {}
        for s in (0.2, 0.5, 0.8):
            for t in (0.2, 0.5, 0.8):
                at, hits = ray(s, t), []
                for k, (m, side) in enumerate(walls):
                    p = _on_plane(at, m, side)
                    length = m["w"] if side == "south" else m["d"]
                    if p and 0 <= p[0] <= length and 0 <= p[1] <= _column(b, index[m["id"]], m, side, p[0])[1] - m["y"]:
                        hits.append((p[2], k))
                if hits:
                    k = min(hits)[1]
                    votes[k] = votes.get(k, 0) + 1
        if not votes:
            return None
        best = max(votes, key=votes.get)
        m, side = walls[best]
        got = on_wall(ray, m, side)
        return dict(got, votes=votes[best]) if got else None
    return land


def on_wall(ray, m: dict, side: str) -> dict | None:
    """Where a box (`_rays`) lies on one wall's plane, its ends kept on the wall; None when it is off it."""
    ends = [_on_plane(ray(s, t), m, side) for s, t in ((0, 0.5), (1, 0.5), (0.5, 1), (0.5, 0))]
    if None in ends:
        return None
    length = m["w"] if side == "south" else m["d"]
    t0, t1 = sorted((ends[0][0], ends[1][0]))
    t0, t1 = max(0.0, t0), min(float(length), t1)
    return {"mass": m, "side": side, "t0": t0, "t1": t1, "j0": ends[2][1], "j1": ends[3][1]} if t1 > t0 else None


def _rows_of(windows: list, m: dict, lead: list) -> list:
    """The rows a wall's windows stand in, as the photo has them: [[foot, height, windows]] from the lowest up, each in
    whole blocks, two blocks of wall between one and the next where there is room. `windows`: [(j0, j1, its number)]
    in rows up the wall; `lead`: the front's rows, which a side wall's keep to where they are nearly the same."""
    rows, groups = wall_rows(m), []
    for j0, j1, k in sorted(windows, key=lambda w: w[0] + w[1]):
        for g in groups:
            a, c = np.median([w[0] for w in g]), np.median([w[1] for w in g])
            if min(j1, c) - max(j0, a) > 0.5 * min(j1 - j0, c - a):
                g.append((j0, j1, k))
                break
        else:
            groups.append([(j0, j1, k)])
    out = []
    for g in groups:
        a, c = float(np.median([w[0] for w in g])), float(np.median([w[1] for w in g]))
        like = next((r for r in lead if abs(r[0] + r[1] / 2 - (a + c) / 2) <= 2), None)
        h = like[1] if like else max(2, min(int(round(c - a)), rows - 2))
        y = like[0] if like else int(round((a + c - h) / 2))
        out.append([max(1, min(rows - 1 - h, y)), h, [w[2] for w in g]])
    out.sort(key=lambda r: r[0])
    for a, c in zip(out, out[1:]):                     # wall between two rows: the lower one gives way
        while a[0] + a[1] + 2 > c[0] and a[1] > 2:
            a[1] -= 1
        while a[0] + a[1] + 1 > c[0] and a[0] > 1:
            a[0] -= 1
        if a[0] + a[1] + 1 > c[0]:
            c[0] = min(rows - 1 - c[1], a[0] + a[1] + 1)
    return out


def _gable_rows(windows: list, m: dict) -> dict:
    """{number: (foot, height)} of the windows up in a wall's gable, those side by side in the photo in one row; None
    for one the slope leaves no room for at its row's height. `windows`: [(j0, j1, its number, the wall's top there)]."""
    rows, groups, out = wall_rows(m), [], {}
    for w in sorted(windows, key=lambda w: w[0] + w[1]):
        g = next((g for g in groups if min(w[1], g[0][1]) - max(w[0], g[0][0]) > 0.5 * min(w[1] - w[0], g[0][1] - g[0][0])), None)
        groups.append([w]) if g is None else g.append(w)
    for g in groups:
        if len(g) < 2:
            continue
        a, c = float(np.median([w[0] for w in g])), float(np.median([w[1] for w in g]))
        h = max(2, min(int(round(c - a)), max(w[3] for w in g) - rows - 1))
        room = sorted(w[3] - 1 - h for w in g)
        y = max(rows, min(int(round((a + c - h) / 2)), max(room[len(g) // 4], int(round((a + c - h) / 2)) - 3)))
        out.update({w[2]: (y, h) if w[3] - 1 - h >= y else None for w in g})
    return out


def _floors_under(m: dict, rows: list) -> list:
    """The floors of a part whose windows stand in `rows` (`_rows_of`): one just under each row, so none crosses a
    window; its own where there are no windows."""
    out, last, least = [0], 0, max(4, round(0.6 * int(m.get("storey_h") or 5)))      # `last`: the top of the row below
    for y, h, _ in rows:
        f = y - (2 if y - 2 > last else 1)
        if f - out[-1] >= least and f >= last:         # (a ground floor's windows may stand high over a plinth)
            out.append(f)
        last = y + h
    for f in sorted(int(f) for f in m.get("floors") or [0]):
        if all(abs(f - g) >= 4 for g in out) and all(not y - 1 <= f <= y + h for y, h, _ in rows):
            out.append(f)
    return sorted(out)


def _refloor(bp: dict, m: dict, rows: list) -> None:
    """A part's floors moved to its front's window rows, and the windows compose drew on its other walls with them."""
    old, new = sorted(int(f) for f in m.get("floors") or [0]), _floors_under(m, rows)
    if new == old:
        return
    top = wall_rows(m) - 1
    for o in bp["openings"]:
        if o["mass"] != m["id"] or o["kind"] != "window":
            continue
        k = max((n for n, f in enumerate(old) if f <= o["y"]), default=0)
        if k < len(new) and new[k] + o["y"] - old[k] + o["h"] <= top:
            o["y"] = new[k] + o["y"] - old[k]
    m["floors"] = new


def place_openings(bp: dict, boxes: list, cam: dict, side_seen: str | None = None, garages: bool = True,
                   lofts: bool = False, spans: list | None = None, plan: dict | None = None) -> tuple:
    """(blueprint, notes): `place_openings_3d` with the photo's camera instead of MapAnything's
    points: `boxes` ([{"label", "box" as fractions of the building's frame}]) are looked at through
    `cam`, and each opening goes on the wall its box covers, where it covers it (`aligned` by the
    outlined walls `spans`), its windows in the rows the photo has them in (`_rows_of`), and the floors
    under those. `lofts`: a door upstairs is a closed one (a barn's). `plan` ({"fronts", "spots"}): where the openings
    and the walls were measured, for a build whose blocks stand as they were (`plan3d`)."""
    from . import plan3d
    from .build import build
    bp = load(copy.deepcopy(bp))
    b = build(bp)
    index = {m["id"]: k for k, m in enumerate(bp["masses"])}
    land, move, new, lost = lander(bp, b, cam), aligned(bp, b, cam, spans), [], []
    if plan:                                           # the windows of a round bay go with it
        bays = plan3d.bay(bp, boxes, plan["spots"], plan["fronts"])
        bp["features"] = [f for f in bp["features"] if f["kind"] != "bay" or not bays] + [f for _, f in bays]
        gone = {n for ks, _ in bays for n in ks}
        boxes = [o for n, o in enumerate(boxes) if n not in gone]
    stand, spots = {}, plan3d.openings(bp, boxes, plan["fronts"], plan["spots"], side_seen) if plan else [land(move(o["box"], False)) for o in boxes]
    up = {}

    def top_at(at):
        m = at["mass"]
        if m["roof"]["type"] in ("spire", "cone", "pyramid", "hip"):         # no wall goes on up under it, as in a gable
            return wall_rows(m)
        return _column(b, index[m["id"]], m, at["side"], (at["t0"] + at["t1"]) / 2)[1] - m["y"]
    for mid in dict.fromkeys(at["mass"]["id"] for at in spots if at):
        lead = []
        for side in ("south", "east", "west"):
            of = [(at["j0"], at["j1"], k, top_at(at)) for k, at in enumerate(spots) if at and at["mass"]["id"] == mid
                  and at["side"] == side and boxes[k]["label"] == "window" and (at["j0"] + at["j1"]) / 2 > wall_rows(at["mass"])]
            up.update(_gable_rows([w for w in of if w[3] >= wall_rows(bp["masses"][index[mid]]) + 3], bp["masses"][index[mid]]))
        for side in ("south", "east", "west"):
            of = [(at["j0"], at["j1"], k) for k, at in enumerate(spots) if at and at["mass"]["id"] == mid and at["side"] == side
                  and boxes[k]["label"] == "window" and (at["j0"] + at["j1"]) / 2 < wall_rows(at["mass"])
                  and at["j1"] - at["j0"] < 1.6 * int(at["mass"].get("storey_h") or 5)]
            if not of:
                continue
            m = bp["masses"][index[mid]]
            rows = _rows_of(of, m, lead)
            stand.update({k: (y, h) for y, h, ks in rows for k in ks})
            if side == "south":
                lead = rows
                _refloor(bp, m, rows)
    for k, (o, at) in enumerate(zip(boxes, spots)):
        if at is None:
            lost.append(f"{o['label']} at {o['box'][0]:.2f}, {o['box'][1]:.2f} of the photo's building: no wall there")
            continue
        m, side, t0, t1, j0, j1 = (at[k] for k in ("mass", "side", "t0", "t1", "j0", "j1"))
        length = m["w"] if side == "south" else m["d"]
        rows = wall_rows(m)
        kind = kind_of({"label": o["label"], "up": (j0 + j1) / 2 / rows, "h": (j1 - j0) / rows, "w_m": t1 - t0,
                        "h_m": j1 - j0}, garages)
        look = dict(_look(bp, m["id"], side), **({"shutters": False} if k in up else {}))
        o_new = None if k in up and up[k] is None else _snap(kind, m, side, t0, t1, j0, j1, length, rows, look, top_at(at),
                                                             up.get(k) or stand.get(k))
        if o_new and lofts and kind == "door" and o_new["kind"] == "window" and o_new["w"] >= 2:
            mats = dict(bp["materials"], **(m.get("materials") or {}))      # a hayloft's door: boards, not glass
            o_new = {**{k: o_new[k] for k in ("mass", "side", "u", "y", "w", "h")}, "kind": "panel", "material": mats["trim"]}
        if o_new:
            new.append(o_new)
        else:
            lost.append(f"{kind} on {m['id']}'s {side} wall at row {(j0 + j1) / 2:.0f}: above its walls (in the roof)")
    return _finish(bp, new, lost, side_seen)


def show_garages(bp: dict) -> None:
    """A garage door in the block of the wall it is in would not be seen: in boards there."""
    for m in bp["masses"]:
        mats = dict(bp["materials"], **(m.get("materials") or {}))
        if mats.get("garage") == mats["wall"] and any(o["kind"] == "garage" and o["mass"] == m["id"] for o in bp["openings"]):
            m["materials"] = dict(m.get("materials") or {}, garage="pale_oak_planks" if mats["wall"] != "pale_oak_planks" else "smooth_quartz")


def _finish(bp: dict, new: list, lost: list, side_seen: str | None) -> tuple:
    """The located openings made to fit together and put in place of the build's own."""
    grown = _fit_garages(bp, new)
    new, joined = _settle(new, {m["id"]: m for m in bp["masses"]})
    tidy = _tidy(new)
    for o in new:
        if o not in tidy:
            lost.append(f"{o['kind']} on {o['mass']}'s {o['side']} wall at {o['u']}: overlaps another")
    # compose's windows go from the walls the photo's windows landed on (a wall the photo shows
    # none on may be hidden behind trees, not blank); its doors and garage doors from every wall
    # the photo shows, when it shows any (a house has one entrance, not one per guess)
    hit = {(o["mass"], o["side"]) for o in tidy if o["kind"] == "window"}
    shown = _shown(bp, side_seen) | {(o["mass"], o["side"]) for o in tidy}
    kinds = {o["kind"] for o in tidy}
    keep = [o for o in bp["openings"] if not (o["kind"] == "window" and (o["mass"], o["side"]) in hit or
                                              o["kind"] in kinds - {"window"} and (o["mass"], o["side"]) in shown)]
    # an arcade's arches stay open: what the photo shows through one is the wall behind it (a window
    # framed in an arch filled a whitewashed loggia with trim)
    arches = [a for a in keep if a["kind"] == "arch"]
    clear = []
    for o in tidy:
        if any(a["mass"] == o["mass"] and a["side"] == o["side"] and o["u"] < a["u"] + a["w"] and a["u"] < o["u"] + o["w"]
               and o["y"] < a["y"] + a["h"] and a["y"] < o["y"] + o.get("h", 2) for a in arches):
            lost.append(f"{o['kind']} on {o['mass']}'s {o['side']} wall at {o['u']}: in an arch (the wall behind it)")
        else:
            clear.append(o)
    tidy = clear
    from .compose import clear_of_clocks
    bp["openings"] = clear_of_clocks(keep + tidy, bp.get("features", []), bp["masses"])
    placed = {k: sum(1 for o in tidy if o["kind"] == k) for k in ("window", "door", "garage")}
    return bp, {"placed": placed, "lost": lost, "grown": grown, "joined": joined}


def photo_fractions(openings: list, garages: bool = True) -> list:
    """The photo's openings (`measure.opening_positions`) as the scores compare them: kind,
    wall, along (across the front, or along its own side wall) and up (its wall's column)."""
    out = []
    for o in openings or []:
        side = o["wall"] != "front"
        out.append({"kind": kind_of(o, garages), "wall": o["wall"],
                    "along": float(o.get("along_wall", o["along"]) if side else o["along"]),
                    "up": float(o.get("up_wall", o["up"]))})
    return out


def fractions(bp: dict, b: dict, side_seen: str | None) -> list:
    """The build's windows, doors and garage doors on the walls a photo from the front (and
    `side_seen`) shows, in the photo's fractions (`photo_fractions`), each with its mass."""
    e = extents(bp, b)
    W = max(1, e["x1"] - e["x0"])
    index = {m["id"]: k for k, m in enumerate(bp["masses"])}
    by_id = {m["id"]: m for m in bp["masses"]}
    shown = _shown(bp, side_seen)
    out = []
    for o in bp["openings"]:
        if o["kind"] not in ("window", "door", "garage") or (o["mass"], o["side"]) not in shown:
            continue
        m = by_id[o["mass"]]
        w, h = o.get("w", 1), o.get("h", 2)
        t = o["u"] + w / 2
        foot, top = _wall_top(b, index[m["id"]], m, o["side"], t)
        up = (m["y"] + o["y"] + h / 2 - foot) / max(1, top - foot)
        if o["side"] == "south":
            wall, along = "front", (m["x"] + t - e["x0"]) / W
        else:                                          # along a side wall from its front corner
            wall = "right" if o["side"] == "east" else "left"
            along = t / m["d"] if o["side"] == "east" else 1.0 - t / m["d"]
        out.append({"kind": o["kind"], "wall": wall, "along": along, "up": up, "mass": o["mass"]})
    return out


def _fit_garages(bp: dict, new: list) -> list:
    """Garage doors side by side on one wall packed with a shared frame column between them,
    near where the photo has them; when they do not fit, narrowed to 3 blocks, and when they
    still do not fit on a side wall, that mass is made deeper (backwards: its front stays)
    rather than a garage door the photo shows being dropped. Returns what was grown."""
    by_id = {m["id"]: m for m in bp["masses"]}
    walls = {}
    for o in new:
        if o["kind"] == "garage":
            walls.setdefault((o["mass"], o["side"]), []).append(o)
    grown = []
    for (mid, side), gs in walls.items():
        if len(gs) < 2:
            continue
        m = by_id[mid]
        gs.sort(key=lambda o: o["u"])
        length = m["w"] if side in ("south", "north") else m["d"]
        need = lambda: sum(o["w"] for o in gs) + len(gs) + 1      # noqa: E731 - frames at both ends, one between
        while need() > length and any(o["w"] > 3 for o in gs):
            max(gs, key=lambda o: o["w"])["w"] -= 1
        if need() > length:
            if side in ("east", "west"):
                extra = need() - length
                m["z"] -= extra
                m["d"] += extra
                if side == "west":                    # u runs from the back corner there
                    for o in bp["openings"] + new:
                        if o["mass"] == mid and o["side"] == "west":
                            o["u"] += extra
                grown.append(f"{mid} made {extra} deeper to fit {len(gs)} garage doors on its {side} wall")
                length = m["d"]
            else:
                continue
        lo = 1
        for o in gs:                                  # left to right, each after the one before
            o["u"] = max(o["u"], lo)
            lo = o["u"] + o["w"] + 1
        hi = length - 1
        for o in reversed(gs):                        # and back inside the wall's right end
            o["u"] = min(o["u"], hi - o["w"])
            hi = o["u"] - 1
    return grown


def _snap(kind: str, m: dict, side: str, t0: float, t1: float, j0: float, j1: float, length: int, rows: int,
          look: dict | None = None, top: int | None = None, row: tuple | None = None):
    """An opening on a wall from its extent in wall units (t along, j up): whole blocks,
    inside the wall, and at the heights a builder would put it: a window in the window band
    of the storey it is in, a door on the ground floor (one wholly on an upper floor, a
    balcony's, as a window there), a garage door at the foot of the wall (below the floor
    above it); a window several storeys tall as tall as it is; one in a gable (the wall there goes on up
    to row `top`) where it is; None for one above that. `row`: (foot, height) of the row the photo has a window
    in, instead of its storey's band. `look`: the style, frame and shutters its
    part's windows have."""
    sh = int(m.get("storey_h") or 5)
    floors = sorted(int(f) for f in (m.get("floors") or [0]))
    width = t1 - t0
    if kind == "garage":
        w = max(3, min(length - 2, int(round(width))))
        h = max(3, min(rows - 1, int(round(j1 - max(0.0, j0))), sh - 1 if len(floors) > 1 else sh))
        u = max(0, min(length - w, int(round((t0 + t1) / 2 - w / 2))))
        return {"mass": m["id"], "side": side, "kind": "garage", "u": u, "y": 0, "w": w, "h": h, "frame": "top",
                "lights": h >= 4 and w <= max(8, 3 * h)}             # a house's has a row of small panes near its top
    jc = (j0 + j1) / 2
    floor = max([f for f in floors if f <= jc] or floors[:1])
    if kind == "door" and (floor > floors[0] and j0 > floor or j0 > floors[0] + max(4, sh)):
        kind = "window"                                # a door upstairs (a balcony's): a tall window there
    if kind == "door":                                 # on the ground floor, as tall as it is
        floor = floors[0]
        w = 2 if width >= 1.6 else 1
        u = max(1, min(length - w - 1, int(round((t0 + t1) / 2 - w / 2))))
        return {"mass": m["id"], "side": side, "kind": "door", "u": u, "y": max(1, min(rows - 3, floor + 1)), "w": w,
                "h": max(2, min(int(round(j1 - max(0.0, j0))), sh - 2, rows - 3 - floor, 5))}
    sill = 2 if sh >= 6 else 1
    y = floor + sill
    h = max(2, min(int(round(j1 - j0)), sh - sill - 1, rows - 1 - y))
    if row is not None:
        y, h = row
    elif top is not None and j0 < rows + 1 and j1 > rows + 1.5 and top >= rows + 3 and jc < top:      # across the eave line
        y = max(1, int(round(j0)))
        h = max(2, min(int(round(j1 - j0)), top - 1 - y))
        look = dict(look or {}, shutters=False)
    elif j1 - j0 >= 1.6 * sh:                          # one window up several storeys: from the storey it starts in
        y = min(floors, key=lambda f: abs(f + sill - j0)) + sill
        h = max(2, min(int(round(j1)), rows - 1) - y)
    elif top is not None and jc > rows and (top < rows + 3 or jc > top):
        return None
    elif top is not None and jc > rows:
        h = max(2, min(int(round(j1 - j0)), top - rows - 1))
        y = max(rows, min(int(round(jc - h / 2)), top - 1 - h))
        look = dict(look or {}, shutters=False)
    elif top is not None and y + h > rows - 1:         # a top storey lower than the others
        h = min(h, max(2, rows - 2))
        y = rows - 1 - h
    if h < 1 or y < 0 or y + h > max(rows - 1, top or 0):
        return None
    w = max(1, min(int(round(width)), length - 2))
    u = max(1, min(length - 1 - w, int(round((t0 + t1) / 2 - w / 2))))
    return {"mass": m["id"], "side": side, "kind": "window", "u": u, "y": y, "w": w, "h": h,
            "t": [t0, t1], **(look or {})}


def _look(bp: dict, mid: str, side: str) -> dict:
    """How a wall's windows look as compose drew them (their style, frame and shutters), for the
    ones put there from the photo: the most common on that wall, else on that mass."""
    ws = [o for o in bp["openings"] if o["kind"] == "window" and o["mass"] == mid]
    ws = [o for o in ws if o["side"] == side] or [o for o in ws if o["side"] == "south"] or ws
    out = {"frame": (bp.get("meta") or {}).get("window_frame", True)}
    if next((m.get("shape", "box") for m in bp["masses"] if m["id"] == mid), "box") != "box":
        out["sill"] = False
    if ws:
        styles = [o.get("style", "rect") for o in ws]
        out["style"] = max(sorted(set(styles)), key=styles.count)
        if side == "south":
            out["shutters"] = any(o.get("shutters") for o in ws)
    return out


def _settle(openings: list, by_id: dict) -> tuple:
    """(openings, how many were joined): each wall's windows floor by floor made to stand side by
    side as a builder would draw them, none dropped: a row's windows share one height, nearly
    equal widths become equal, neighbours that touch once in whole blocks are moved and narrowed
    until a block of wall is between them, and only where the wall has no room for that joined
    into one wide window with a mullion between them."""
    out = [o for o in openings if o["kind"] != "window"]
    rows = {}
    for o in openings:
        if o["kind"] == "window":
            rows.setdefault((o["mass"], o["side"], o["y"]), []).append(o)
    joined = 0
    for (mid, side, y), ws in rows.items():
        m = by_id[mid]
        length = m["w"] if side in ("south", "north") else m["d"]
        ws.sort(key=lambda o: sum(o["t"]))
        hs = sorted(o["h"] for o in ws)
        h = hs[len(hs) // 2]
        wid = sorted(o["w"] for o in ws)[len(ws) // 2]
        for o in ws:
            if abs(o["h"] - h) <= 1:
                o["h"] = h
            if abs(o["w"] - wid) <= 1:
                o["w"] = wid
        # doors and garage doors on the same rows keep their place: the windows go between them
        walls = sorted((o["u"] - 1, o["u"] + o["w"] + 1) for o in out if o["mass"] == mid and o["side"] == side
                       and o["y"] < y + h and y < o["y"] + o.get("h", 2) + 1)
        spans, lo = [], 1
        for a, b in walls:
            if a - lo >= 1:
                spans.append((lo, a))
            lo = max(lo, b)
        if length - 1 - lo >= 1:
            spans.append((lo, length - 1))
        groups = {}
        for o in ws:
            c = sum(o["t"]) / 2
            if spans:
                sp = min(spans, key=lambda s: max(s[0] - c, c - s[1], 0))
                groups.setdefault(sp, []).append(o)
        for (lo, hi), g in groups.items():
            while len(g) > 1 and 2 * len(g) - 1 > hi - lo:      # no room for a block of wall between each
                k = min(range(len(g) - 1), key=lambda i: g[i + 1]["t"][0] - g[i]["t"][1])
                a, b = g[k], g.pop(k + 1)
                a["t"] = [min(a["t"][0], b["t"][0]), max(a["t"][1], b["t"][1])]
                a["w"] = max(a["w"], min(hi - lo, round(a["t"][1] - a["t"][0])))
                joined += 1
            while sum(o["w"] for o in g) + len(g) - 1 > hi - lo and any(o["w"] > 1 for o in g):
                max(g, key=lambda o: o["w"])["w"] -= 1
            at = lo
            for o in g:                                # left to right, each clear of the one before
                o["u"] = max(at, round(sum(o["t"]) / 2 - o["w"] / 2))
                at = o["u"] + o["w"] + 1
            at = hi
            for o in reversed(g):                      # and back inside the right end
                o["u"] = min(o["u"], at - o["w"])
                at = o["u"] - 1
            out += [o for o in g if o["u"] >= 0 and o["u"] + o["w"] <= length]
    for o in out:
        o.pop("t", None)
        if o["kind"] == "window" and o["w"] >= 5:      # a wide window's panes
            o["mullions"] = list(range(2, o["w"] - 1, 3))
    return out, joined


def _tidy(openings: list) -> list:
    """Drop openings that overlap one already kept on the same wall (whole frames included), the
    bigger first; a door or garage door before windows."""
    def gap(a, b):
        return 2 if a["kind"] == b["kind"] == "window" and True in (a.get("frame"), b.get("frame")) else 1
    order = sorted(openings, key=lambda o: (o["kind"] == "window", -(o["w"] * o.get("h", 2))))
    kept = []
    for o in order:
        clash = any(k["mass"] == o["mass"] and k["side"] == o["side"]
                    # a block between them (a whole frame round either: room for both)
                    and o["u"] - gap(o, k) < k["u"] + k["w"] and k["u"] - gap(o, k) < o["u"] + o["w"]
                    and o["y"] - 1 < k["y"] + k.get("h", 2) and k["y"] - 1 < o["y"] + o.get("h", 2)
                    and not (o["kind"] == k["kind"] == "garage"          # garage doors share a frame column
                             and (o["u"] >= k["u"] + k["w"] + 1 or k["u"] >= o["u"] + o["w"] + 1))
                    for k in kept)
        if not clash:
            kept.append(o)
    return kept
