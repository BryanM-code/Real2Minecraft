"""The drawing of the front: one set of outlines on the photo that everything on the building's
front is built from.

The vision model places boxes on a photo far more exactly than it describes positions in words,
so it is asked to outline things (`trace`), one kind at a time: wall surfaces, roofs, details
(posts, shutters, bays...) and what lies on the ground. Code then checks the outlines
(`settle`): what is off the building, drawn twice or impossible goes (a shutter with no window
beside it, a band of trim as tall as a storey). Where the photo's pixels show a patch of wall
unlike the rest of its outline (`odd_patches`), the model is asked about that spot alone, close up
(`ask_patch`): brick at one end of a wall, a band of stone along its foot.

A drawing is {"items": [{"kind", "box", ...}]}, boxes as fractions of the photo (x0, y0, x1, y1):

    wall         material, colour, lab (the photo's own colour there, L*a*b*)
    gable        a front gable's triangle: material or colour, lab
    porch_roof   a lower roof along the wall
    post, shutter, bay, vent, chimney, dormer, step, railing         colour, lab
    drive, path, hedge, bush, bed, fence, garden_wall, lawn, tree    colour

`front.draw_on` puts one on a build.
"""
from __future__ import annotations

import numpy as np

WALLS = """Outline every separate wall surface on the front of the main building: each area of wall that is one material and
one colour, split where the material, the colour, the storey's overhang or the building's part changes. JSON only: a list of
{"bbox_2d": [x1, y1, x2, y2], "label": "<material>, <colour>, <which part>"}."""
ROOFS = """Outline every separate roof surface of the main building (main roof, lower roofs, porch roofs, each front gable).
JSON only: a list of {"bbox_2d": [x1, y1, x2, y2], "label": "<gable end|slope|porch roof>, <colour>"}."""
DETAILS = """Outline every porch post, shutter, bay window, chimney, dormer, vent, step and railing on the main building.
JSON only: a list of {"bbox_2d": [x1, y1, x2, y2], "label": "<what it is>, <colour>"}."""
GROUND = """Outline what lies on the ground and stands in front of and beside the main building: driveway, path, hedge, bush,
flower bed, fence, garden wall, lawn, tree. JSON only: a list of {"bbox_2d": [x1, y1, x2, y2], "label": "<what it is>, <colour>"}."""
PATCH = """The red box marks one area on a building. What is the surface inside the red box? Reply with JSON only:
{"surface": "wall|window|door|roof|plant|shadow|other",
 "material": "brick|stone|stucco|wood_siding|timber_frame|logs|concrete|metal|glass",
 "colour": "<a word or two>", "same_as_around": true|false (whether it is the same wall as the wall just outside the box)}"""
LIMIT = 1500                 # tokens an answer: about 30 boxes

# words of a label -> what it is; the first that is found
MATERIALS = (("brick", "brick"), ("half-timber", "timber_frame"), ("timber fram", "timber_frame"), ("log", "logs"),
             ("stucco", "stucco"), ("plaster", "stucco"), ("render", "stucco"), ("adobe", "stucco"), ("paint", "stucco"),
             ("stone", "stone"), ("masonry", "stone"), ("granite", "stone"), ("marble", "stone"), ("concrete", "concrete"),
             ("glass", "glass"), ("metal", "metal"), ("steel", "metal"), ("siding", "wood_siding"), ("clapboard", "wood_siding"),
             ("shingle", "wood_siding"), ("wood", "wood_siding"), ("board", "wood_siding"), ("plank", "wood_siding"))
PLAIN = ("brick", "stone", "concrete", "marble", "granite", "sandstone")      # materials that are colours too
DETAIL_KINDS = (("shutter", "shutter"), ("bay", "bay"), ("chimney", "chimney"), ("dormer", "dormer"), ("vent", "vent"),
                ("railing", "railing"), ("step", "step"), ("stair", "step"), ("post", "post"), ("column", "post"), ("pillar", "post"))
GROUND_KINDS = (("driveway", "drive"), ("drive", "drive"), ("path", "path"), ("walkway", "path"), ("sidewalk", "path"),
                ("pavement", "path"), ("hedge", "hedge"), ("bush", "bush"), ("shrub", "bush"), ("flower", "bed"), ("bed", "bed"),
                ("fence", "fence"), ("garden wall", "garden_wall"), ("lawn", "lawn"), ("grass", "lawn"), ("tree", "tree"))


def trace(vlm, image) -> dict:
    """The model's outlines as it gave them: {"walls", "roofs", "details", "ground"}, each a list of
    {"box": 0-1000, "label"}."""
    from .describe import ask
    from .vision import boxes
    return {name: boxes(ask(*vlm, image, prompt, LIMIT))
            for name, prompt in (("walls", WALLS), ("roofs", ROOFS), ("details", DETAILS), ("ground", GROUND))}


def word_of(label: str, table) -> str | None:
    label = str(label).lower()
    return next((kind for word, kind in table if word in label), None)


def overlap(a, b) -> float:
    """The share of box `a` inside box `b`."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return max(0.0, w) * max(0.0, h) / area if area > 0 else 0.0


def same(a, b) -> bool:
    return overlap(a, b) > 0.7 and overlap(b, a) > 0.7


def _colour(label: str) -> str:
    """The colour in a label "<what>, <colour>, <where>"."""
    from .materials import word_lab
    words = [p.strip() for p in str(label).lower().split(",")]
    named = [p for p in words if p != "wood" and word_lab(p)]
    return next((p for p in named if p not in PLAIN), named[0] if named else "")      # ("brick, dark brown": dark brown)


def _seen(rgb, mask, box, skip=()) -> list | None:
    """The most common colour (L*a*b*) of the building's pixels in a box, outside the boxes `skip`."""
    from .segment import lab_colours, palette
    H, W = mask.shape
    keep = np.zeros_like(mask)
    keep[int(box[1] * H):int(np.ceil(box[3] * H)), int(box[0] * W):int(np.ceil(box[2] * W))] = True
    keep &= mask
    for s in skip:
        keep[max(0, int(s[1] * H) - 1):int(s[3] * H) + 2, max(0, int(s[0] * W) - 1):int(s[2] * W) + 2] = False
    if keep.sum() < 25:
        return None
    pal = palette(lab_colours(rgb[keep]))
    return pal["centres"][int(np.argmax(pal["weights"]))]


def settle(raw: dict, openings: list, rgb: np.ndarray, mask: np.ndarray) -> dict:
    """The outlines that can be true, cleaned up (see the module docstring). `openings`: the windows,
    doors and garage doors ({"box": 0-1000, "label"}); `mask`: the building's pixels."""
    H, W = mask.shape
    cols, rows = np.flatnonzero(mask.any(0)), np.flatnonzero(mask.any(1))
    if not len(cols):
        return {"items": []}
    frame = (cols[0] / W, rows[0] / H, (cols[-1] + 1) / W, (rows[-1] + 1) / H)
    fw, fh = frame[2] - frame[0], frame[3] - frame[1]

    def norm(b, on_building=True):
        b = [min(1.0, max(0.0, v / 1000.0)) for v in b]
        if on_building:
            b = [max(b[0], frame[0]), max(b[1], frame[1]), min(b[2], frame[2]), min(b[3], frame[3])]
        return b if b[2] - b[0] > 0.004 and b[3] - b[1] > 0.004 else None

    def covered(b) -> float:
        part = mask[int(b[1] * H):max(int(b[1] * H) + 1, int(b[3] * H)), int(b[0] * W):max(int(b[0] * W) + 1, int(b[2] * W))]
        return float(part.mean()) if part.size else 0.0
    ops = [(str(o.get("label")), norm(o["box"])) for o in openings]
    ops = [(k, b) for k, b in ops if b]
    windows = [b for k, b in ops if "door" not in k]
    doors = [b for k, b in ops if "door" in k]
    items = []

    def add(kind, box, **more):
        if any(i["kind"] == kind and same(i["box"], box) for i in items):
            return
        items.append({"kind": kind, "box": [round(v, 4) for v in box], **more})
    for r in raw.get("roofs") or []:
        b = norm(r["box"])
        if b is None or covered(b) < 0.3:
            continue
        label = r["label"]
        if "gable" in label:
            add("gable", b, material=word_of(label, MATERIALS), colour=_colour(label))
        elif "porch" in label or b[1] > frame[1] + 0.3 * fh and b[3] - b[1] < 0.25 * fh:
            add("porch_roof", b, colour=_colour(label))
    for d in raw.get("details") or []:
        b, kind = norm(d["box"]), word_of(d["label"], DETAIL_KINDS)
        if b is None or kind is None or covered(b) < 0.3:
            continue
        w, h = b[2] - b[0], b[3] - b[1]
        if kind == "post" and (h < 2.0 * w * W / H or w > 0.12 * fw or h < 0.08 * fh):
            continue
        if kind == "shutter":                          # beside a window, as tall as it, and no door's
            near = [v for v in windows if max(v[0] - b[2], b[0] - v[2]) < 1.2 * w + 0.01 * fw
                    and min(v[3], b[3]) - max(v[1], b[1]) > 0.6 * max(h, v[3] - v[1])]
            if not near or any(max(v[0] - b[2], b[0] - v[2]) < 0.6 * w for v in doors):
                continue
        if kind == "bay" and any(overlap(v, b) > 0.5 for v in doors):
            continue
        add(kind, b, colour=_colour(d["label"]))
    skip = [b for _, b in ops] + [i["box"] for i in items if i["kind"] in ("shutter", "post", "porch_roof")]
    for w in raw.get("walls") or []:
        b, material = norm(w["box"]), word_of(w["label"], MATERIALS)
        if b is None or "roof" in w["label"] or covered(b) < 0.35 or (b[2] - b[0]) * (b[3] - b[1]) < 0.004 * fw * fh:
            continue
        if any(overlap(b, o) > 0.6 and overlap(o, b) > 0.5 for _, o in ops):        # a door or window outlined as wall
            continue
        add("wall", b, material=material, colour=_colour(w["label"]), part=w["label"].split(",")[-1].strip())
    for p in raw.get("patches") or []:                 # what the close-ups said
        if p.get("surface") == "wall" and not p.get("same_as_around") and p.get("material"):
            add("wall", p["box"], material=p["material"], colour=p.get("colour") or "", part="patch")
    for i in items:
        if i["kind"] in ("wall", "gable", "shutter", "post"):
            i["lab"] = _seen(rgb, mask, i["box"], skip if i["kind"] in ("wall", "gable") else ())
    for g in raw.get("ground") or []:
        b, kind = norm(g["box"], False), word_of(g["label"], GROUND_KINDS)
        if b and kind:
            add(kind, b, colour=_colour(g["label"]))
    return {"items": items, "frame": [round(float(v), 4) for v in frame]}


CELLS = 44                   # the building's width in cells, for the patches
ODD = 15.0                   # a cell this far off its wall's colour (L*a*b*, lightness halved) is another surface
MOST = 4                     # close-ups a photo


def odd_patches(drawing: dict, openings: list, rgb: np.ndarray, mask: np.ndarray) -> list:
    """Boxes of wall unlike the walls outlined as the same thing: runs of cells whose colour is far
    from the usual one of every outline of that material and colour, big enough to matter, the
    biggest first."""
    from .segment import lab_colours
    H, W = mask.shape
    if not drawing.get("frame"):
        return []
    fr = drawing["frame"]
    step = max(4, int((fr[2] - fr[0]) * W / CELLS))
    free = mask.copy()
    boxes = [[v / 1000.0 for v in o["box"]] for o in openings] + \
        [i["box"] for i in drawing["items"] if i["kind"] in ("shutter", "post", "porch_roof", "gable", "bay", "step", "chimney")]
    for b in boxes:
        free[max(0, int(b[1] * H) - 3):int(b[3] * H) + 4, max(0, int(b[0] * W) - 3):int(b[2] * W) + 4] = False
    out, grids, groups = [], [], {}
    for wall in [i for i in drawing["items"] if i["kind"] == "wall"]:
        x0, y0, x1, y1 = (int(wall["box"][0] * W), int(wall["box"][1] * H), int(wall["box"][2] * W), int(wall["box"][3] * H))
        nx, ny = (x1 - x0) // step, (y1 - y0) // step
        if nx < 3 or ny < 3:
            continue
        cells = np.full((ny, nx, 3), np.nan)
        for r in range(ny):
            for c in range(nx):
                win = (slice(y0 + r * step, y0 + (r + 1) * step), slice(x0 + c * step, x0 + (c + 1) * step))
                if free[win].mean() > 0.4:
                    cells[r, c] = np.median(rgb[win][free[win]], 0)
        known = ~np.isnan(cells[..., 0])
        if known.sum() < 12:
            continue
        lab = np.where(known[..., None], lab_colours(np.nan_to_num(cells)), np.nan)
        grids.append((wall, x0, y0, nx, ny, known, lab))
        groups.setdefault((wall.get("material"), wall.get("colour")), []).append(lab[known])
    for wall, x0, y0, nx, ny, known, lab in grids:
        usual = np.median(np.concatenate(groups[wall.get("material"), wall.get("colour")]), 0)
        off = np.nan_to_num(np.linalg.norm((lab - usual) * (0.5, 1, 1), axis=-1)) > ODD
        seen = np.zeros_like(off)
        for r, c in np.argwhere(off):
            if seen[r, c]:
                continue
            todo, group = [(r, c)], []
            seen[r, c] = True
            while todo:
                a, b = todo.pop()
                group.append((a, b))
                for p, q in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                    if 0 <= p < ny and 0 <= q < nx and off[p, q] and not seen[p, q]:
                        seen[p, q] = True
                        todo.append((p, q))
            g = np.array(group)
            (r0, c0), (r1, c1) = g.min(0), g.max(0) + 1
            inside = known[r0:r1, c0:c1].sum()
            if len(g) < 5 or len(g) < 0.03 * known.sum() or len(g) < 0.6 * inside or min(r1 - r0, c1 - c0) < 2:
                continue
            box = [(x0 + c0 * step) / W, (y0 + r0 * step) / H, (x0 + c1 * step) / W, (y0 + r1 * step) / H]
            if not any(overlap(box, i["box"]) > 0.6 for i in drawing["items"] if i["kind"] == "wall" and i is not wall):
                out.append((len(g), [round(float(v), 4) for v in box]))
    out.sort(key=lambda t: -t[0])
    kept = []
    for _, b in out:
        if not any(same(b, k) for k in kept):
            kept.append(b)
    return kept[:MOST]


def ask_patch(vlm, image, box) -> dict:
    """What the model says one spot is, shown close up with a red box round it."""
    from PIL import ImageDraw

    from .describe import ask, parse_json
    W, H = image.size
    x0, y0, x1, y1 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    pad = max(x1 - x0, y1 - y0, 0.12 * W)
    view = (int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(W, x1 + pad)), int(min(H, y1 + pad)))
    im = image.convert("RGB").crop(view)
    s = 768 / max(im.size)
    im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))))
    ImageDraw.Draw(im).rectangle([(x0 - view[0]) * s, (y0 - view[1]) * s, (x1 - view[0]) * s, (y1 - view[1]) * s],
                                 outline=(255, 0, 0), width=3)
    js = parse_json(ask(*vlm, im, PATCH, 120)) or {}
    return {"box": box, "surface": str(js.get("surface") or "").lower(), "material": word_of(js.get("material") or "", MATERIALS)
            or (str(js.get("material")).lower() if js.get("material") else None),
            "colour": str(js.get("colour") or "").lower(), "same_as_around": bool(js.get("same_as_around"))}


def draw(vlm, image, openings: list, mask: np.ndarray) -> dict:
    """The whole drawing of a photo, with the model's own outlines under "raw"."""
    rgb = np.array(image.convert("RGB"))
    raw = trace(vlm, image)
    first = settle(raw, openings, rgb, mask)
    raw["patches"] = [ask_patch(vlm, image, b) for b in odd_patches(first, openings, rgb, mask)]
    return {**settle(raw, openings, rgb, mask), "raw": raw}
