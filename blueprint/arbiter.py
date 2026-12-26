"""Where two readings of a photo disagree, one close question about that very spot.

The vision model reads a photo in many separate questions, and their answers sometimes contradict
each other. Taking one of them on trust builds its mistakes, and a score made of the same answers
cannot tell. So each disagreement is put to the model again, with a red box round the spot, asked
twice or more with the choices the other way round, and only a clear answer changes anything:

- which way a block's roof runs, where the roof questions and the outlines differ (`WAY`);
- whether an outlined block is one, or only the side wall of the block next to it (`SIDE`);
- whether a porch stands where one reading has it and another has none (`PORCH`).

`settle` finds and asks them, `apply` gives a photo's facts with what was settled.
"""
from __future__ import annotations

import copy

from .describe import ask, parse_json

WAYS = {"triangle": "z", "eave": "x", "both": "x"}         # a front wall's top -> which way the ridge runs
TOPS = {"x": "eave", "z": "triangle"}
OUTLINED = {"x": "slope to the camera", "z": "gable end to the camera"}

WAY = """Look at WHERE. Find the wide wall that faces the camera most (not the wall round the corner). What is directly above that wall?
A: FIRST
B: SECOND
Reply with JSON only: {"answer": "A|B"}"""
ABOVE = {"x": "the roof's own surface (shingles, tiles or metal), starting at a level edge and sloping up and away from the camera",
         "z": "a wall that carries on up to a point, a triangle under the two sloping edges of the roof"}
SIDE = """The red box marks a part of the building in this photo. What is it?
LIST
Reply with JSON only: {"answer": "WORDS"}"""
SIDES = (("side", "only a side wall: the building turns a corner there, and this wall and the front wall next to it stand under one and the same roof"),
         ("own", "a section of its own beside the rest of the building: it has its own roof, or is lower, higher, or stands further forward or back"))
PORCH = """What is inside the red box?
LIST
Reply with JSON only: {"answer": "WORDS"}"""
PORCHES = (("porch", "a porch or covered entrance: a low roof, or a roof on columns, standing out in front of the wall, with an open covered space "
                     "under it where people can stand"),
           ("roof", "part of the building's own roof, over its rooms, or an eave"),
           ("wall", "wall, windows, a cornice, a band or a sign: nothing stands out over an open space"),
           ("awning", "a cloth awning or a shutter"), ("other", "something else, or another building"))


def _boxed(photo, box):
    """The photo with a red box (pixels) drawn on it."""
    from PIL import ImageDraw
    im = photo.convert("RGB").copy()
    ImageDraw.Draw(im).rectangle([round(v) for v in box], outline=(255, 0, 0), width=max(3, im.width // 250))
    return im


def _close(image, box, across: float = 0.25, up: float = 0.3, down: float = 0.15):
    """An image cut out round a box (pixels), enlarged when it is small."""
    w, h = box[2] - box[0], box[3] - box[1]
    cut = image.crop((int(max(0, box[0] - across * w - 20)), int(max(0, box[1] - up * h - 20)),
                      int(min(image.width, box[2] + across * w + 20)), int(min(image.height, box[3] + down * h + 20))))
    s = min(3.0, 900 / max(cut.size))
    return cut.resize((int(cut.width * s), int(cut.height * s))) if s > 1 else cut


def _answer(vlm, image, prompt: str, limit: int = 40):
    return (parse_json(ask(*vlm, image, prompt, limit)) or {}).get("answer")


def _pick(vlm, image, prompt: str, choices) -> list:
    """The answers to a question with a list of choices, asked with the list both ways round."""
    out = []
    for listed in (choices, choices[::-1]):
        text = prompt.replace("LIST", "\n".join(f'- "{a}": {b}' for a, b in listed))
        out.append(_answer(vlm, image, text.replace("WORDS", "|".join(a for a, _ in listed))))
    return out


def ask_way(vlm, photo, box, words: str) -> list:
    """Four answers ("x", "z" or None) to which way a part's roof runs: pointed at with a red box and in words, each
    with the choices both ways round."""
    out = []
    for image, where in ((_boxed(photo, box), "the part of the building inside the red box"),
                         (photo, "the building in this photo: " + words)):
        for a, b in (("x", "z"), ("z", "x")):
            got = _answer(vlm, image, WAY.replace("WHERE", where).replace("FIRST", ABOVE[a]).replace("SECOND", ABOVE[b]))
            out.append({"A": a, "B": b}.get(got))
    return out


def verdict(votes: list) -> str | None:
    """The answer clearly more than half of the askings give: both of two, three of four."""
    top = max(set(votes), key=votes.count)
    return top if top is not None and votes.count(top) > len(votes) / 2 else None


def way_of(roof: str) -> str | None:
    """Which way an outlined block's roof runs."""
    return "z" if "gable" in roof or "gambrel" in roof else "x" if "slope" in roof or "hip" in roof else None


def _whole(b: dict, size) -> list:
    """An outlined block's wall and roof as one box, in pixels."""
    bs = [b["wall"]] + ([b["top"]] if b["top"] else [])
    return [min(q[0] for q in bs) * size[0], min(q[1] for q in bs) * size[1], max(q[2] for q in bs) * size[0], max(q[3] for q in bs) * size[1]]


def suspect(blocks: list, side: str) -> int | None:
    """The outlined block that may be only a side wall: the outermost one on the side the photo shows, narrower than
    the block beside it and about as high (asked of any block, the question calls too many real sections a side wall:
    6 of 14, against none with these limits); neither a tower."""
    if len(blocks) < 2 or side not in ("left", "right"):
        return None
    k, q = (0, 1) if side == "left" else (len(blocks) - 1, len(blocks) - 2)
    b, c = blocks[k], blocks[q]
    if "tower" in (b["block"], c["block"]):
        return None
    wide = [v["wall"][2] - v["wall"][0] for v in (b, c)]
    top = [min(v["wall"][1], v["top"][1] if v["top"] else 1.0) for v in (b, c)]
    high = max(1e-6, c["wall"][3] - top[1])
    flat = "flat" in b["roof"] and "flat" in c["roof"]
    if wide[0] > 0.8 * wide[1] or abs(top[0] - top[1]) > 0.33 * high or flat and abs(b["wall"][1] - c["wall"][1]) > 0.2 * high:
        return None
    return k


def disputed_porches(facts: dict, read: dict, porches: list, items: list) -> list:
    """The porches some readings have and others do not, as boxes of the building's frame down to the ground:
    [{"box", "from": "outline" | "trace"}]."""
    form, has = read.get("form") or {}, (read.get("looks") or {}).get("features") or {}
    said = [str(form.get("porch") or "none") != "none"]
    asked = [has.get(n) for n in ("porch", "veranda", "portico")]
    said += [True] if any(asked) else [False] if all(a is False for a in asked) else []
    ground = [p for p in porches if p["what"] != "balcony"]
    if ground:                                         # outlined: disputed when no other reading has one
        return [] if any(said) else [{"box": [*p["box"][:3], max(p["box"][3], 0.98)], "from": "outline"} for p in ground]
    traced = [i["box"] for i in items if i["kind"] == "porch_roof" and i["box"][1] > 0.25]
    traced.sort(key=lambda b: b[0] - b[2])             # the widest first; more than two are no porches
    return [{"box": [*b[:3], 1.0], "roof": b, "from": "trace"} for b in traced[:2]]


def settle(vlm, photo, facts: dict, read: dict, blocks: list, porches: list, items: list) -> dict:
    """Every disagreement about a photo, asked: {"side": {...} | None, "ways": [...], "porches": [...]}, each with its
    "votes" and what they say. `blocks`, `porches` and `items` are the settled outlines (`massing`, `porches`, `front.framed`)."""
    from .massing import source_of
    from .vision import part_words
    parts = [p for p in (read.get("form") or {}).get("parts") or [] if isinstance(p, dict)]
    out = {"side": None, "ways": [], "porches": []}
    k = suspect(blocks, ((facts.get("locate") or {}).get("side")))
    if k is not None:
        votes = _pick(vlm, _boxed(photo, _whole(blocks[k], photo.size)), SIDE, SIDES)
        out["side"] = {"block": k, "votes": votes, "is": verdict(votes)}
        if out["side"]["is"] == "side":
            gone = same_part(blocks, parts, k)
            blocks, parts = without_side(blocks, k), [p for n, p in enumerate(parts) if n != gone]
    if parts and blocks:
        source = source_of(blocks, parts)
        for n, (b, src) in enumerate(zip(blocks, source)):
            seen, drawn = WAYS.get((parts[src].get("roof_seen") or {}).get("front_top")), way_of(b["roof"])
            if "tower" in (b["block"], parts[src].get("part")) or not seen or not drawn or seen == drawn:
                continue
            words = part_words(len(blocks), n, "main" if b["block"] == "main" else "wing")
            votes = ask_way(vlm, photo, _whole(b, photo.size), words)
            out["ways"].append({"block": n, "part": src, "votes": votes, "is": verdict(votes) or seen})
    x0, y0, x1, y1 = facts["frame"]
    for p in disputed_porches(facts, read, porches, items):
        box = [x0 + p["box"][0] * (x1 - x0), y0 + p["box"][1] * (y1 - y0), x0 + p["box"][2] * (x1 - x0), y0 + p["box"][3] * (y1 - y0)]
        votes = _pick(vlm, _close(_boxed(photo, box), box), PORCH, PORCHES)
        says = verdict(votes)
        out["porches"].append(dict(p, votes=votes, **{"is": None if says is None and "porch" in votes else says == "porch"}))
    return out


def without_side(blocks: list, k: int) -> list:
    """The outlined blocks without the k-th, a side wall."""
    return [b for n, b in enumerate(blocks) if n != k]


def apply(settled: dict | None, read: dict, blocks: list, porches: list, items: list) -> dict:
    """What a photo's readings are once their disagreements are settled: {"read", "blocks", "porches", "items",
    "porch_boxes"}, copies where something changed. "porch_boxes": where the photo has porches, to score a build
    against ([] none, None when that is not settled: then it is not scored)."""
    settled = settled or {}
    read, blocks = copy.deepcopy(read), copy.deepcopy(blocks)
    form = read.get("form") or {}
    parts = [p for p in form.get("parts") or [] if isinstance(p, dict)]
    side = settled.get("side") or {}
    if side.get("is") == "side" and side["block"] < len(blocks):
        k = side["block"]
        gone = same_part(blocks, parts, k)
        blocks = without_side(blocks, k)
        if gone is not None:                           # the form has it as a part too
            if parts[gone].get("part") == "main":
                parts[1 if gone == 0 else gone - 1]["part"] = "main"
            parts = form["parts"] = [p for n, p in enumerate(parts) if n != gone]
            for of, key in ((read, "roofs"), (read.get("looks") or {}, "parts")):      # (listed part by part)
                if isinstance(of.get(key), list):
                    of[key] = [v for n, v in enumerate(of[key]) if n != gone]
    for w in sorted(settled.get("ways") or [], key=lambda w: _wide(blocks, w["block"])):      # the widest block last
        if w["block"] >= len(blocks) or w["part"] >= len(parts):
            continue
        b, p, way = blocks[w["block"]], parts[w["part"]], w["is"]
        if way_of(b["roof"]) != way:
            b["roof"] = OUTLINED[way]
        seen = p.setdefault("roof_seen", {})
        if WAYS.get(seen.get("front_top")) != way:
            seen["front_top"] = TOPS[way]
        p["ridge"] = "parallel" if way == "x" else "perpendicular"
    asked = settled.get("porches") or []
    no = [a for a in asked if a["is"] is False]
    kept = [p for p in porches if p["what"] == "balcony" or not any(a["from"] == "outline" and _over(a["box"], p["box"]) > 0.9 for a in no)]
    if any(a["from"] == "trace" for a in asked):       # the tracing's alone: only those that may be there
        stands = [a["roof"] for a in asked if a["from"] == "trace" and a["is"] is not False]
        items = [i for i in items if i["kind"] != "porch_roof" or any(_over(b, i["box"]) > 0.9 for b in stands)]
    boxes = [p["box"] for p in kept] + [a["box"] for a in asked if a["is"] and a["from"] == "trace"]
    has = (read.get("looks") or {}).get("features") or {}
    none = all(has.get(n) is False for n in ("porch", "veranda", "portico"))
    if any(a["is"] and a["from"] == "trace" for a in asked):
        read.setdefault("looks", {})["features"] = dict(has, porch=True)
    if any(a["is"] is None for a in asked) or not boxes and not none:
        boxes = None
    return {"read": read, "blocks": blocks, "porches": kept, "items": items, "porch_boxes": boxes}


def same_part(blocks: list, parts: list, k: int) -> int | None:
    """The form's part that is outlined block k, a side wall, too; None when the form has none for it."""
    q = 1 if k == 0 else k - 1
    if len(blocks) != len(parts) or len(parts) < 2 or "tower" in (parts[k].get("part"), parts[q].get("part")):
        return None
    return k if _level(parts[k], parts[q]) else None


def _wide(blocks: list, k: int) -> float:
    return blocks[k]["span"][1] - blocks[k]["span"][0] if k < len(blocks) else 0.0


def _level(a: dict, b: dict) -> bool:
    """Whether two parts of a form have eaves about as high: a side wall read as a part has its block's."""
    h = [float(p.get("eave_m") or 0) for p in (a, b)]
    return min(h) > 0 and max(h) < 1.2 * min(h)


def _over(a, b) -> float:
    """How much of box b lies in box a."""
    both = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return both / max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
