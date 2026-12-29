"""Which pixels of a photo are the building. A semantic segmentation model (EoMT-L trained
on ADE20K's 150 classes, MIT licence, `tue-mps/ade20k_semantic_eomt_large_512`) labels every
pixel; the building classes inside the main building's box (the vision model's, from
`vision.locate`) are the building, and the trees, cars, people, fences and poles in front of
it are occluders: building the photo hides, which the outline comparison leaves out. The
model runs in r2m_vlm (0.6 GB of GPU memory, 0.1 s a photo); everything after the label
map is plain numpy.

ADE20K draws a facade's windows and doors as part of the building, so they come from the
vision model's boxes instead (`vision.openings`).
"""
from __future__ import annotations

import numpy as np

MODEL = "tue-mps/ade20k_semantic_eomt_large_512"
# ADE20K class ids
BUILDING = (0, 1, 25, 48, 79, 84,                  # wall, building, house, skyscraper, hovel, tower
            8, 14, 42, 53, 59, 86, 106, 38, 95, 121, 148, 51)   # window, door, column, stairs, stairway,
                                                   # awning, canopy, railing, bannister, step, clock, grandstand
OCCLUDER = (4, 17, 72, 66, 125,                    # tree, plant, palm, flower, pot
            20, 80, 83, 102, 76, 103, 127, 116, 90,   # car, bus, truck, van, boat, ship, bicycle, minibike, airplane
            12, 126, 32, 87, 93, 136, 43, 123, 149, 132, 138, 69, 104, 88, 114)
MIN_SHARE = 0.01            # a building smaller than this share of the photo is a failed cut-out


def load(device: str = "cuda"):
    """(processor, model) on the GPU in bf16, or on the CPU in fp32 (when a llama.cpp vision
    model fills the GPU)."""
    import torch
    import transformers.models.eomt.modeling_eomt as E
    from transformers import AutoImageProcessor, EomtForUniversalSegmentation
    E.requires_backends = lambda *a, **k: None     # only the training loss needs scipy
    proc = AutoImageProcessor.from_pretrained(MODEL)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = EomtForUniversalSegmentation.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    return proc, model


def labels(seg, image) -> np.ndarray:
    """(H, W) ADE20K class ids of a PIL image."""
    import torch
    proc, model = seg
    inputs = proc(images=image, return_tensors="pt").to(model.device)
    inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    with torch.no_grad():
        out = model(**inputs)
    lab = proc.post_process_semantic_segmentation(out, target_sizes=[(image.height, image.width)])[0]
    return lab.cpu().numpy().astype(np.int16)


def box_pixels(box, width: int, height: int, grow: float = 0.0) -> tuple:
    """A box in the vision model's 0-1000 coordinates as pixels (x0, y0, x1, y1, end
    exclusive), grown by `grow` of the photo's size on each side and clipped to it."""
    x0, y0, x1, y1 = (float(v) for v in box)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    gx, gy = grow * width, grow * height
    return (max(0, int(x0 * width / 1000 - gx)), max(0, int(y0 * height / 1000 - gy)),
            min(width, int(np.ceil(x1 * width / 1000 + gx))), min(height, int(np.ceil(y1 * height / 1000 + gy))))


def _components(mask: np.ndarray) -> np.ndarray:
    """Connected component ids (0 = background, 4-connected) of a small boolean mask, by
    flood fills on a PIL image (no scipy here)."""
    from PIL import Image, ImageDraw
    h, w = mask.shape
    im = Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).copy()   # its own pixels: fromarray's are read-only
    comp = np.zeros((h, w), np.int32)
    k = 0
    todo = mask.copy()
    while todo.any() and k < 250:
        y, x = np.argwhere(todo)[0]
        k += 1
        ImageDraw.floodfill(im, (int(x), int(y)), 0)            # this component goes dark
        now = np.array(im) == 0
        newly = now & todo
        comp[newly] = k
        todo &= ~newly
    comp[todo] = k + 1                                         # beyond 250 components: one lump
    return comp


def slender(mask: np.ndarray) -> float:
    """How many times as high as wide the building's pixels are, its spire and the low things beside its foot not
    counted in the width; 0 where it runs out of the photo at a side (its width is not known then)."""
    if not mask.any() or max(mask[:, :3].any(1).mean(), mask[:, -3:].any(1).mean()) > 0.05:
        return 0.0
    rows = mask[mask.any(1)]
    wide = rows.shape[1] - rows[:, ::-1].argmax(1) - rows.argmax(1)
    return float(len(rows) / np.percentile(wide, 85))


def without_specks(building: np.ndarray) -> np.ndarray:
    """Without the pieces under 3% of the biggest one (at a quarter of the resolution)."""
    h, w = building.shape
    s = max(1, int(round(max(h, w) / 256)))
    small = building[::s, ::s]
    if not small.any():
        return building
    comp = _components(small)
    sizes = np.bincount(comp.ravel())
    sizes[0] = 0
    keep_small = np.isin(comp, np.flatnonzero(sizes >= 0.03 * sizes.max()))
    return building & np.repeat(np.repeat(keep_small, s, 0), s, 1)[:h, :w]


def main_building(lab: np.ndarray, box=None) -> dict:
    """The building's pixels in a label map: building classes inside the main building's box
    (0-1000 coordinates; the whole photo without one), its biggest pieces only; occluders
    inside the box; the frame (x0, y0, x1, y1, end exclusive) the building fills, carried out
    to the box where occluders hide its ends."""
    h, w = lab.shape
    inbox = np.zeros((h, w), bool)
    bx = box_pixels(box, w, h, 0.02) if box is not None else (0, 0, w, h)
    inbox[bx[1]:bx[3], bx[0]:bx[2]] = True
    building = np.isin(lab, BUILDING) & inbox
    occl = np.isin(lab, OCCLUDER) & inbox
    building = without_specks(building)
    out = {"mask": building, "occluders": occl, "box": list(bx), "share": float(building.mean())}
    return dict(out, **framed(building, occl, box))


def framed(building: np.ndarray, occl: np.ndarray, box=None) -> dict:
    """The frame of the building's pixels ({"frame", "ok", "occluded", "visible"}, see `main_building`)."""
    h, w = building.shape
    bx = box_pixels(box, w, h, 0.02) if box is not None else (0, 0, w, h)
    if not building.any():
        return dict(frame=list(bx), ok=False, occluded=0.0)
    ys, xs = np.nonzero(building)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    # where trees or cars fill the strip between the building's edge and the model's box
    # (not grown), the building goes on behind them
    hidden = occl | building
    rb = box_pixels(box, w, h) if box is not None else bx
    if x0 > rb[0] and occl[y0:y1, rb[0]:x0].mean() >= 0.4:
        x0 = rb[0]
    if x1 < rb[2] and occl[y0:y1, x1:rb[2]].mean() >= 0.4:
        x1 = rb[2]
    if y0 > rb[1] and occl[rb[1]:y0, x0:x1].mean() >= 0.4:
        y0 = rb[1]
    if y1 < rb[3] and occl[y1:rb[3], x0:x1].mean() >= 0.4:
        y1 = rb[3]
    area = max(1, (x1 - x0) * (y1 - y0))
    return dict(frame=[x0, y0, x1, y1], ok=bool(building.mean() >= MIN_SHARE),
                occluded=float(occl[y0:y1, x0:x1].sum() / area),
                visible=float(hidden[y0:y1, x0:x1].mean()))


JUMP = 0.05                  # a step in the (log) distance between neighbouring pixels: another object begins
BEHIND, BEFORE = 0.2, 0.5    # (log) distances past the building's walls, or short of them, that are not the building
FAR = 0.7                    # and past them, that is no part of it whatever it looks like; blocks this far apart are two buildings


def by_distance(mask: np.ndarray, building: np.ndarray, dist: np.ndarray, valid: np.ndarray, blocks: list,
                parts: int = 0) -> tuple:
    """The building's pixels put right by how far away everything is (`dist`, at any size, where `valid`): what
    stands beside its outlined blocks and clearly behind them (a neighbour, a hazy city, sky taken for a
    building) or far in front of them is taken out, and a block outlined mostly beside the cut-out is added
    (`building`: the pixels of any building). A wall that recedes has no jump in it, and stays whole; so does what
    rises over the building's own roof (a tower, a chimney), what it encloses (a porch's back wall), and a big
    piece where the reading has more `parts` than are outlined (a wing set back). Blocks with a wide gap between
    them are two buildings, one behind the other: the bigger in the photo is kept. (the pixels, the numbers of the
    blocks that are not the building's, the pixels of what stands before it)."""
    from PIL import Image
    h, w = dist.shape
    small = lambda m: np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127       # noqa: E731
    m, b = small(mask), small(building)
    z = np.log(np.maximum(dist, 1e-3))
    step = np.zeros((h, w), bool)
    dy, dx = np.abs(np.diff(z, axis=0)) > JUMP, np.abs(np.diff(z, axis=1)) > JUMP
    step[:-1] |= dy
    step[:, :-1] |= dx
    solid = valid & ~step
    walls, added = [], np.zeros((h, w), bool)
    gone = _other_building(z, b & valid, blocks)
    theirs = np.zeros((h, w), bool)
    for n in gone:
        x0, y0, x1, y1 = (int(v * k) for v, k in zip(blocks[n]["wall"], (w, h, w, h)))
        theirs[y0:y1, x0:x1] = True
    for n, q in enumerate(blocks):
        if n in gone:
            continue
        x0, y0, x1, y1 = (int(v * k) for v, k in zip(q["wall"], (w, h, w, h)))
        inner = np.zeros((h, w), bool)
        inner[y0:y1, x0 + (x1 - x0) // 4:max(x0 + 1, x1 - (x1 - x0) // 4)] = True
        inner &= ~theirs
        here = inner & solid
        if (here & m).sum() < 0.4 * max(1, (here & b).sum()):      # mostly beside the cut-out: its own distance
            here &= b & ~m
            if here.sum() < 50:
                continue
            at = float(np.median(z[here]))
            top = q["top"] or q["wall"]
            box = np.zeros((h, w), bool)
            box[int(min(top[1], q["wall"][1]) * h):y1, max(0, x0 - w // 50):x1 + w // 50] = True
            near = box & ~m & valid & (np.abs(z - at) < BEHIND)
            part = near & b                            # with what is mirrored in its glass (sky, trees)
            added |= part | near & np.maximum.accumulate(part, 1) & np.maximum.accumulate(part[:, ::-1], 1)[:, ::-1]
            walls.append((at, inner))
        elif (here & m).sum() >= 50:
            walls.append((float(np.median(z[here & m])), inner))
    if not walls:
        return mask, [], np.zeros_like(mask)
    comp = _components(m & solid)
    state = np.zeros((h, w), np.int8)                  # 1 the building's, 2 not
    for k in range(1, int(comp.max()) + 1):
        at = comp == k
        if not at.any():
            continue
        d = float(np.median(z[at]))
        off = all(d - a > BEHIND for a, _ in walls) or all(a - d > BEFORE for a, _ in walls)
        state[at] = 2 if off and not any((at & i).sum() > 0.4 * i.sum() for _, i in walls) else 1
    for _ in range(12):                                # the pixels between two objects go with the nearest
        todo = m & (state == 0)
        if not todo.any():
            break
        p = np.pad(state, 1)
        near = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
        state[todo & (near == 2).any(0)] = 2
        state[todo & (near == 1).any(0)] = 1
    kept = m & (state != 2)
    p = np.pad(kept, 1)
    left, right = np.maximum.accumulate(kept, 1), np.maximum.accumulate(kept[:, ::-1], 1)[:, ::-1]
    walls_at = [a for a, _ in walls]
    apart = _components(m & (state == 2))
    for k in range(1, int(apart.max()) + 1):
        at = apart == k
        if not at.any():
            continue
        known = z[at & valid]
        past = float(np.median(known)) - max(walls_at) if len(known) else 0.0
        on_it, beside = (at & p[2:, 1:-1]).sum(), (at & p[1:-1, :-2]).sum() + (at & p[1:-1, 2:]).sum()
        if (at & left & right).mean() > 0.5 * at.mean() or past < FAR and (
                on_it > 0.6 * beside or parts > len(blocks) and not gone and at.sum() > 0.12 * m.sum()):
            state[at] = 1
    full = lambda a: np.array(Image.fromarray(a.astype(np.uint8) * 255).resize(mask.shape[::-1], Image.NEAREST)) > 127     # noqa: E731
    out = state == 2
    before = out & valid & (z < min(walls_at) - BEHIND)
    for _ in range(2):                                 # and the rim the two outlines leave between them
        p = np.pad(out, 1)
        out = out | (p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]) & ~(solid & kept)
    new = (mask & ~full(out)) | full(added)
    return without_specks(new) if out.any() or added.any() else mask, gone, full(before) & mask


def _other_building(z: np.ndarray, known: np.ndarray, blocks: list) -> list:
    """The numbers of the blocks that belong to another building than most of what is outlined does: where the
    blocks stand in two groups, one more than twice as far away as the other. `z`: (log) distances, where `known`."""
    h, w = z.shape
    cut = [tuple(slice(int(q["wall"][a] * n), max(int(q["wall"][a] * n) + 1, int(q["wall"][a + 2] * n))) for a, n in ((1, h), (0, w)))
           for q in blocks]
    at = []
    for k, c in enumerate(cut):
        own = known.copy()
        for j, o in enumerate(cut):
            if j != k:
                own[o] = False
        v = z[c][own[c]] if own[c].sum() >= 100 else z[c][known[c]]
        if len(v) >= 50:
            at.append((*np.percentile(v, [15, 85]), len(v), k))
    groups, hi = [], None
    for lo, up, n, k in sorted(at):
        if hi is None or lo - hi > FAR:
            groups.append([])
        groups[-1].append((n, k))
        hi = up if hi is None else max(hi, up)
    if len(groups) < 2:
        return []
    kept = max(groups, key=lambda g: sum(n for n, _ in g))
    return sorted(k for g in groups if g is not kept for _, k in g)


# --- colours ---------------------------------------------------------------------------------

def lab_colours(rgb: np.ndarray) -> np.ndarray:
    """CIE L*a*b* (D65) of sRGB values (..., 3) in 0-255."""
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def palette(lab: np.ndarray, k: int = 3, iters: int = 10) -> dict:
    """The `k` main colours of L*a*b* pixels (k-means from evenly spaced lightness) and the
    share of the pixels each covers."""
    lab = lab.reshape(-1, 3)
    if len(lab) > 4000:
        lab = lab[np.linspace(0, len(lab) - 1, 4000).astype(int)]
    order = np.argsort(lab[:, 0])
    c = lab[order[np.linspace(0, len(lab) - 1, k + 2)[1:-1].astype(int)]].copy()
    for _ in range(iters):
        near = np.argmin(((lab[:, None, :] - c[None]) ** 2).sum(-1), 1)
        for j in range(k):
            if (near == j).any():
                c[j] = lab[near == j].mean(0)
    w = np.bincount(near, minlength=k) / len(lab)
    return {"centres": c.round(1).tolist(), "weights": w.round(3).tolist()}


def palette_distance(p: dict, q: dict, eps: float = 4.0) -> float:
    """The mean colour difference (CIE76 delta E) of moving one palette's shares onto the
    other's colours (an entropy-smoothed transport, Sinkhorn)."""
    a, b = np.asarray(p["weights"], float) + 1e-9, np.asarray(q["weights"], float) + 1e-9
    a, b = a / a.sum(), b / b.sum()
    cost = np.linalg.norm(np.asarray(p["centres"])[:, None] - np.asarray(q["centres"])[None], axis=-1)
    kern = np.exp(-cost / eps) + 1e-30
    u, v = np.ones_like(a), np.ones_like(b)
    for _ in range(200):
        u = a / (kern @ v)
        v = b / (kern.T @ u)
    plan = u[:, None] * kern * v[None]
    return float((plan * cost).sum() / plan.sum())


def zone_colours(rgb: np.ndarray, mask: np.ndarray, frame, skip=None) -> dict:
    """The main colours of the building's walls (the frame's lower 60%) and of its top (the
    upper 20%: the roof where one shows, else the top of the walls); `skip` leaves pixels out
    (the windows)."""
    x0, y0, x1, y1 = frame
    h = y1 - y0
    keep = mask.copy()
    if skip is not None:
        keep &= ~skip
    out = {}
    for name, (a, b) in (("wall", (y0 + int(0.4 * h), y1)), ("top", (y0, y0 + max(1, int(0.2 * h))))):
        sel = np.zeros_like(keep)
        sel[a:b, x0:x1] = True
        sel &= keep
        if sel.sum() >= 20:
            out[name] = palette(lab_colours(rgb[sel]))
    return out


def part_colours(rgb: np.ndarray, mask: np.ndarray, parts: list, skip=None) -> dict:
    """The photo's own colours, {"wall", "roof", "parts": {part number: {"wall", "lower", "roof"}}}
    in L*a*b*: the building's columns shared out by the parts' widths, each part's rows by its walls'
    height against its roof's (the form's metres); each zone's most common colour, `skip`
    (windows) left out. A roof only where its slope faces the camera."""
    import math
    cols = np.flatnonzero(mask.any(0))
    if len(cols) == 0:
        return {}

    def num(p, k, d=0.0):
        try:
            return float(p.get(k) or d)
        except (TypeError, ValueError):
            return d

    def common(sel):
        if sel.sum() < 60:
            return None
        pal = palette(lab_colours(rgb[sel]))
        return pal["centres"][int(np.argmax(pal["weights"]))], int(sel.sum())
    keep = mask & ~skip if skip is not None else mask
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    widths = [num(p, "width_m") for p in parts]
    if not parts or not all(w > 0 for w in widths):
        widths = [num(p, "share", 1.0) for p in parts] or [1.0]
    total, at, zones, found = sum(widths), 0.0, {"wall": [], "roof": []}, {}
    for i, w in enumerate(widths):
        p = parts[i] if i < len(parts) else {}
        a, b = x0 + (x1 - x0) * at / total, x0 + (x1 - x0) * (at + w) / total
        at += w
        inset = 0.08 * (b - a)
        a, b = int(a + inset), max(int(a + inset) + 1, int(b - inset))
        rows = np.flatnonzero(mask[:, a:b].any(1))
        if len(rows) == 0:
            continue
        top, foot = int(rows[0]), int(rows[-1]) + 1
        roof, seen = str(p.get("roof") or ""), (p.get("roof_seen") or {}).get("front_top")
        slope = roof not in ("flat", "not_visible", "") and seen in (None, "eave", "both") and \
            p.get("ridge") != "perpendicular" or roof in ("hip", "pyramid", "pagoda", "mansard", "hip_and_gable", "cone", "spire", "dome",
                                                               "onion_dome")
        eave = num(p, "eave_m", 3.0 * num(p, "storeys", 1.0))
        rise = math.tan(math.radians(min(70.0, num(p, "pitch_deg", 35.0)))) * num(p, "depth_m", 8.0) / 2 if slope else 0
        eave_row = top + int((foot - top) * rise / max(eave + rise, 1e-6))
        out = {}
        bands = {"wall": (eave_row + 0.12 * (foot - eave_row), foot - 0.08 * (foot - eave_row))}
        n = max(1, int(num(p, "storeys", 1.0)))
        if n > 1:
            bands["lower"] = (foot - (foot - eave_row) / n * 0.85, foot - 0.03 * (foot - top))
            bands["wall"] = (bands["wall"][0], foot - (foot - eave_row) / n)
        if slope:
            bands["roof"] = (top + 0.1 * (eave_row - top), eave_row - 0.15 * (eave_row - top))
        for name, (r0, r1) in bands.items():
            sel = np.zeros_like(keep)
            sel[int(r0):int(r1), a:b] = True
            c = common(sel & keep)
            if c:
                out[name] = c[0]
                if name in zones:
                    zones[name].append((c[1], c[0]))
        found[i] = out
    res = {"parts": found}
    for name, got in zones.items():
        if got:
            res[name] = max(got)[1]                        # the biggest zone's
    return res


# colour words, for the log of what is off (`materials.pick`), at rough L*a*b*
COLOUR_WORDS = {"white": (95, 0, 2), "cream": (88, 1, 14), "beige": (78, 3, 15), "yellow": (85, 0, 50),
                "light grey": (78, 0, 1), "grey": (60, 0, 0), "dark": (30, 0, 0), "black": (12, 0, 0),
                "brown": (40, 12, 22),
                "red": (42, 45, 30), "orange": (65, 30, 55), "pink": (75, 20, 5), "green": (50, -30, 20),
                "blue": (55, -5, -30), "tan": (70, 6, 22)}


def colour_word(lab) -> str:
    """The nearest colour word to an L*a*b* colour."""
    return min(COLOUR_WORDS, key=lambda w: float(np.linalg.norm(np.subtract(COLOUR_WORDS[w], lab))))
