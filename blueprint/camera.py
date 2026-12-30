"""The photo's camera, and builds drawn through it.

A camera is {"yaw", "eye", "dist", "tilt"}: the direction the photo was taken from (degrees;
0 looks at the front, negative from the front right), its height above the building's foot and
its distance from the building's middle, both in widths of the building's front (so the same
camera fits a build of any size), and how far it is tipped to look at the building's middle
(1) rather than level (0: upright walls stay upright). `from_measure` takes it from
MapAnything's measurement; `fit` moves it a little to where a build's outline fits the photo's
best, held near the measured one so it does not make up for a wrong build.

    outline    a build's silhouette through a camera (fast: points, no colours)
    picture    a build through a camera: colours, and what and whose block each pixel shows
"""
from __future__ import annotations

import math

import numpy as np

EYE_M = 1.6              # a photographer's eyes above the ground
TILTS = (0.0, 0.5, 1.0)
# how far the fit may go from the measured camera before it costs 0.02 of the outline score:
# degrees round, degrees up, a share nearer or farther
LEEWAY = {"yaw": 8.0, "up": 6.0, "dist": 0.25}


def from_measure(side: str, measure: dict | None) -> dict:
    """The camera MapAnything measured; the vision model says which side it stands on
    (`side`: left, right or none). A typical one without a measurement."""
    m = measure or {}
    width = max(float(m.get("width_m") or 0.0), 0.0)
    yaw, pitch, dist = 30.0, 4.0, 2.0
    if width > 0 and m.get("distance_m"):
        yaw = abs(float(m.get("camera_yaw_deg", 30.0)))
        pitch = max(-60.0, min(70.0, float(m.get("camera_pitch_deg", 4.0))))
        dist = max(0.7, min(12.0, float(m["distance_m"]) / width))
        eye = float(m.get("height_m") or width * 0.6) / 2 / width + math.tan(math.radians(pitch)) * dist
        eye = max(eye, min(EYE_M / width, 0.25))
    else:
        eye = 0.15
    yaw = 0.0 if side not in ("left", "right") else max(12.0, min(65.0, yaw)) * (1 if side == "left" else -1)
    return {"yaw": round(yaw, 2), "eye": round(min(eye, 6.0), 4), "dist": round(dist, 3), "tilt": 0.5}


def from_fronts(start: dict, fronts: list, occ: np.ndarray) -> dict:
    """The camera `start` moved to where the 3D measurement has it before the building's front walls (`measure.fronts`),
    for a build whose walls stand as they were measured."""
    width, middle, _ = frame(occ)
    left, right, near = min(f["from"] for f in fronts), max(f["to"] for f in fronts), max(f["at"] for f in fronts)
    if near > -1e-3 or right - left < 1e-3:
        return start
    unit = width / (right - left)
    x = left * unit + width / 2                        # the building's middle, to the right of the camera
    z = occ.any((0, 1)).nonzero()[0].max() + 1 - near * unit - middle[2]
    d = math.hypot(x, z) / width
    return dict(start, yaw=round(math.degrees(math.atan2(x, z)), 2), dist=round(d, 3), eye=round(start["eye"] * d / start["dist"], 4))


def frame(occ: np.ndarray) -> tuple:
    """(front width, middle, foot) of a build's blocks (a boolean (X, Y, Z) grid), in blocks."""
    idx = np.argwhere(occ)
    lo, hi = idx.min(0), idx.max(0) + 1
    return float(hi[0] - lo[0]), (lo + hi) / 2.0, float(lo[1])


def axes(cam: dict, width: float, middle: np.ndarray, foot: float) -> tuple:
    """(position, right, up, towards the viewer) of a camera in the build's coordinates."""
    yaw = math.radians(cam["yaw"])
    d = cam["dist"] * width
    pos = np.array([middle[0] - math.sin(yaw) * d, foot + cam["eye"] * width, middle[2] + math.cos(yaw) * d])
    n = pos - middle
    n[1] *= cam.get("tilt", 1.0)
    n /= np.linalg.norm(n)
    right = np.cross([0.0, 1.0, 0.0], n)
    right /= np.linalg.norm(right)
    return pos, right, np.cross(n, right), n


def project(points: np.ndarray, cam_axes: tuple) -> tuple:
    """(right, up, distance) of points on a plane one unit from the camera."""
    pos, right, up, n = cam_axes
    q = points - pos
    depth = np.maximum(-(q @ n), 0.25)
    return (q @ right) / depth, (q @ up) / depth, depth


def surface_points(occ: np.ndarray) -> np.ndarray:
    """Points on the blocks with a side showing: enough for a silhouette without holes."""
    p = np.pad(occ, 1)
    inner = (p[2:, 1:-1, 1:-1] & p[:-2, 1:-1, 1:-1] & p[1:-1, 2:, 1:-1] & p[1:-1, :-2, 1:-1] & p[1:-1, 1:-1, 2:]
             & p[1:-1, 1:-1, :-2])
    c = np.argwhere(occ & ~inner).astype(np.float32)
    steps = (0.0, 0.5, 1.0) if len(c) < 4000 else (0.0, 1.0) if len(c) < 15000 else (0.5,)   # a block is a pixel there
    o = np.array(np.meshgrid(steps, steps, steps), np.float32).reshape(3, -1).T
    if len(c) == 0:
        return np.empty((0, 3), np.float32)
    # each point once, in order: marked on a grid of half blocks
    half = np.zeros(tuple(2 * n + 1 for n in occ.shape), bool)
    q = (2 * c).astype(np.int32)
    for d in (2 * o).astype(np.int32):
        half[q[:, 0] + d[0], q[:, 1] + d[1], q[:, 2] + d[2]] = True
    return np.argwhere(half).astype(np.float32) / 2


def outline(points: np.ndarray, size: tuple, cam: dict, px: int = 150) -> np.ndarray:
    """The silhouette of a build (`surface_points`, `frame`) through a camera, cropped, its
    longer side `px` pixels."""
    from PIL import Image, ImageFilter
    u, v, _ = project(points, axes(cam, *size))
    s = (px - 1) / max(float(np.ptp(u)), float(np.ptp(v)), 1e-9)
    m = np.zeros((px + 4, px + 4), bool)
    m[((v.max() - v) * s).astype(int) + 2, ((u - u.min()) * s).astype(int) + 2] = True
    im = Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    m = np.array(im) > 127
    ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    return m[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]


def likeness(silhouette: np.ndarray, photo: dict) -> float:
    """How well a silhouette covers the photo's (`score.photo_facts`), 0-1."""
    from .score import _kept, fit_square
    a, b, keep = fit_square(silhouette), photo["square"], _kept(photo)
    return float((a & b & keep).sum() / max(1, ((a | b) & keep).sum()))


def fit(occ: np.ndarray, photo: dict, start: dict, rounds: int = 3) -> tuple:
    """(camera, likeness): the camera near `start` through which a build's outline fits the
    photo's best, one setting at a time in steps that shrink."""
    pts, size = surface_points(occ), frame(occ)
    half = (occ.any((1, 2)).sum() / 2 + 3, occ.any((0, 1)).sum() / 2 + 3)      # the ground it stands on, and a margin
    seen = {}

    def up(cam):
        return math.degrees(math.atan2(cam["eye"], cam["dist"]))

    def cost(cam):
        key = tuple(round(cam[k], 4) for k in ("yaw", "eye", "dist", "tilt"))
        if key not in seen:
            x, z = (cam["dist"] * size[0] * f(math.radians(cam["yaw"])) for f in (math.sin, math.cos))
            if abs(x) < half[0] and abs(z) < half[1]:          # over the building, or inside it
                seen[key] = (-1.0 - math.dist((x, z), half) / 1e6, 0.0)
                return seen[key]
            off = ((cam["yaw"] - start["yaw"]) / LEEWAY["yaw"]) ** 2 + ((up(cam) - up(start)) / LEEWAY["up"]) ** 2 \
                + (math.log(cam["dist"] / start["dist"]) / LEEWAY["dist"]) ** 2
            like = likeness(outline(pts, size, cam), photo)
            seen[key] = (like - 0.02 * off, like)
        return seen[key]

    def moved(cam, far, turn):
        """`far` times as far, `turn` degrees higher round the building."""
        d = max(0.6, cam["dist"] * far)
        return dict(cam, dist=d, eye=max(0.02, math.tan(math.radians(min(75.0, up(cam) + turn))) * d))
    # from several places first: near a wall a camera a little farther fits worse before it fits better
    turns = (0.0,) if start["yaw"] == 0.0 else (-8.0, 0.0, 8.0)
    best = max((dict(moved(start, far, turn), yaw=start["yaw"] + y, tilt=t) for far in (1.0, 1.5, 2.2)
                for turn in (-8.0, 0.0, 8.0) for y in turns for t in TILTS), key=lambda c: cost(c)[0])
    step = {"yaw": 8.0, "up": 5.0, "dist": 1.25}
    for _ in range(rounds):
        for key, d in step.items():
            for sign in (-1, 1):
                c = dict(best)
                if key == "yaw":
                    if start["yaw"] == 0.0 and abs(c["yaw"] + sign * d) > 10:
                        continue
                    c["yaw"] = best["yaw"] + sign * d
                elif key == "dist":                      # nearer or farther along the same line of sight
                    c = moved(best, d ** sign, 0.0)
                else:
                    c = moved(best, 1.0, sign * d)
                if cost(c)[0] > cost(best)[0]:
                    best = c
        best = max((dict(best, tilt=t) for t in TILTS), key=lambda c: cost(c)[0])
        step = {"yaw": step["yaw"] / 2, "up": step["up"] / 2, "dist": 1 + (step["dist"] - 1) / 2}
    return {k: round(float(v), 4) for k, v in best.items()}, cost(best)[1]


def picture(build: dict, cam: dict, size: int = 512, about: dict | None = None) -> dict | None:
    """A build (`build.build`) through a camera: {"rgba" (transparent background), "labels" (what
    each pixel shows: an index into `build.LABELS`, -1 nothing), "parts" (1 + its mass, 0 none, -1
    nothing)}. `about`: the same building without its ground, which the camera stays set on. Each block's faces towards the camera are drawn, the farthest block first."""
    from PIL import Image, ImageDraw

    from .minecraft.colours import colour_table, game_colour
    from .minecraft.schem import palette_grid
    from .render import SUPERSAMPLE, _CUBE_BOX, _base_name, _blockstate, SHADE, _box_faces, \
        _shape_boxes, _surface
    grid, names = palette_grid(build["shape"], build["material"])     # (Y, Z, X)
    grid = np.transpose(grid, (2, 0, 1))
    air = np.array([str(n).split("[", 1)[0].endswith("air") or not n for n in names])
    solid = ~air[grid]
    if not solid.any():
        return None
    boxes = [_shape_boxes(_base_name(n), _blockstate(n)) for n in names]
    whole = np.array([b == _CUBE_BOX for b in boxes]) & ~air
    glass = np.array(["glass" in n for n in names])
    see = _surface(whole[grid]) | (solid & ~whole[grid])              # hidden only behind whole blocks
    full = np.pad(whole[grid] & ~glass[grid], 1)
    full_glass = np.pad(whole[grid], 1)
    size3 = frame(solid)
    if about is not None:
        width, middle, foot = frame(about["shape"] > 0)
        shift = np.array(about["origin"], float) - np.array(build["origin"], float)
        size3 = width, middle + shift, foot + shift[1]
    ax = axes(cam, *size3)
    pos = ax[0]
    idx = np.argwhere(see)
    corners, block, shade = [], [], []
    pal = grid[idx[:, 0], idx[:, 1], idx[:, 2]]
    for p in np.unique(pal):
        at = np.flatnonzero(pal == p)
        cells = idx[at]
        for box in boxes[p]:
            for normal, quad in _box_faces(box):
                nv, quad = np.array(normal), np.array(quad)
                on = cells + quad[0]
                keep = ((pos - on) @ nv) > 0             # facing the camera ...
                if whole[p]:                             # ... and not against another whole block
                    nb = cells + nv + 1
                    hid = (full_glass if glass[p] else full)[nb[:, 0], nb[:, 1], nb[:, 2]]
                    keep &= ~hid
                k = np.flatnonzero(keep)
                if len(k):
                    corners.append(cells[k][:, None, :] + quad[None])
                    block.append(at[k])
                    shade.append(np.full(len(k), SHADE[normal], np.float32))
    if not corners:
        return None
    corners, block, shade = np.concatenate(corners).astype(float), np.concatenate(block), np.concatenate(shade)
    u, v, _ = project(corners.reshape(-1, 3), ax)
    if about is not None:                              # the building fills the picture, the ground runs out of it
        u, v, _ = project(surface_points(about["shape"] > 0) + shift, ax)
        grow = 0.12 * float(np.ptp(u))
        u, v = np.array([u.min() - grow, u.max() + grow]), np.array([v.min() - grow, v.max() + grow / 2])
    px = size * SUPERSAMPLE
    s = px * 0.94 / max(float(np.ptp(u)), float(np.ptp(v)), 1e-9)
    mu, mv = (u.max() + u.min()) / 2, (v.max() + v.min()) / 2
    u, v, _ = project(corners.reshape(-1, 3), ax)
    xy = np.stack([(u - mu) * s + px / 2, (mv - v) * s + px / 2], -1).reshape(-1, 4, 2)
    # the farthest block first; inside a block, its faces by their own distance
    far = np.linalg.norm(idx[block] + 0.5 - pos, axis=1) + 1e-3 * np.linalg.norm(corners.mean(1) - pos, axis=1)
    canvas = Image.new("I", (px, px), 0)
    draw = ImageDraw.Draw(canvas)
    flat = np.round(xy, 1).reshape(-1, 8)
    for i in np.argsort(-far, kind="stable"):
        draw.polygon(flat[i].tolist(), fill=int(i) + 1)
    face = np.array(canvas).astype(np.int64)
    drawn = face > 0
    f = np.maximum(face - 1, 0)
    colours = colour_table(names, game_colour)[pal].astype(np.float32)
    rgb = colours[block[f]] * shade[f][..., None]
    rgba = np.dstack([rgb * drawn[..., None], drawn * 255.0]).astype(np.uint8)
    b = idx[block[f[::SUPERSAMPLE, ::SUPERSAMPLE]]]
    on = drawn[::SUPERSAMPLE, ::SUPERSAMPLE]
    codes = {k: np.where(on, build[g][b[..., 0], b[..., 1], b[..., 2]].astype(np.int32), -1)
             for k, g in (("labels", "labels"), ("parts", "part"))}
    im = Image.fromarray(rgba, "RGBA").resize((size, size), Image.BOX)
    return {"rgba": np.array(im), **codes}
