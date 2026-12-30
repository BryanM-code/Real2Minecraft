"""Where two readings of a photo disagree, one close question about that very spot.

The vision model reads a photo in many separate questions, and their answers sometimes contradict
each other. Taking one of them on trust builds its mistakes, and a score made of the same answers
cannot tell. So each disagreement is put to the model again, with a red box round the spot, asked
twice or more with the choices the other way round, and only a clear answer changes anything:

- which way a block's roof runs, where the roof questions and the outlines differ (`WAY`);
- whether an outlined block is one, or only the side wall of the block next to it (`SIDE`);
- whether a porch stands where one reading has it and another has none (`PORCH`);
- whether what reaches out past the foot of a tower is its base or other buildings, and what stands before it (`BASE`, `HALL`);
- whether each outlined chimney and dormer is one (`ROOFTOP`, `THING`): asked to outline a list of
  things, the model finds one of each, a gable's window for a dormer and a spire for a chimney.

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


ROOFTOP = """Look only at the roof of the main building in this photo. Outline each dormer (an upright window with its own small roof, standing out of the
sloping roof; a window in a gable wall or lying flat in the roof is none) and each chimney (a brick, stone or metal stack for smoke; a spire, a
turret or an ornament is none). JSON only: a list of {"bbox_2d": [x1, y1, x2, y2], "label": "dormer|chimney, <colour>"}. A roof with none of these: []."""
THING = """What is inside the red box, on this building?
LIST
Reply with JSON only: {"answer": "WORDS"}"""
THINGS = (("dormer", "a dormer: an upright window with its own small roof, standing out of the sloping roof"),
          ("gable", "the pointed top of the building's own wall, or a window in that wall"),
          ("skylight", "a window lying flat in the slope of the roof"),
          ("chimney", "a chimney: a brick, stone or metal stack that smoke comes out of"),
          ("tower", "a turret, cupola, spire, pinnacle or ornament"),
          ("wall", "a plain window, a wall, a part of the roof or a pipe"), ("other", "something else, or another building"))
ROOFTOPS = ("chimney", "dormer")
PLAN = """Imagine looking straight down on the main building in this photo. What shape do its outer walls make on the ground?
LIST
Reply with JSON only: {"answer": "WORDS"}"""
PLANS = (("box", "a rectangle or several rectangles: its walls meet at right angles, also where the photo looks at a corner"),
         ("wedge", "a wedge, like a slice of cake or an iron: its two long walls run together into one narrow end, far sharper than a right angle"),
         ("round", "a circle, an oval or another curve"), ("other", "something else, or it cannot be told"))
BASE = """The red box marks the foot of the tall building in this photo, with what stands to the left and to the right of the tower. What is it?
LIST
Reply with JSON only: {"answer": "WORDS"}"""
BASES = (("base", "the tower's own lowest floors, wider than the tower: terraces or a podium that it rises out of"),
         ("others", "separate buildings beside, behind or in front of the tower, which is no wider at its foot"),
         ("ground", "no floors of a building: trees, walls, steps or open ground"))
HALL = """What is inside the red box, at the foot of the tower?
LIST
Reply with JSON only: {"answer": "WORDS"}"""
HALLS = (("round", "an entrance hall or pavilion that stands out, with a round, curved wall like a drum: it gets darker or its lines closer towards "
                   "both sides"),
         ("straight", "an entrance hall or pavilion that stands out, with straight, flat walls: evenly light, with lines evenly apart"),
         ("roof", "only a flat roof or a canopy over the doors"), ("none", "nothing stands out there: a plain part of the wall, trees or ground"))
MOST = 10                # outlined chimneys and dormers looked at per photo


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


def rooftop(vlm, photo, frame, items: list) -> list:
    """Every chimney and dormer outlined on a photo, by the tracing (`items`) and by a question about the roof alone,
    looked at close up: [{"box", "said" (the roof question's name for it), "votes", "is"}], boxes as fractions of the building's frame."""
    from .vision import boxes
    x0, y0, x1, y1 = frame
    found, kinds = [], []
    for b in boxes(ask(*vlm, photo, ROOFTOP, 700)):
        kinds.append("dormer" if "dormer" in b["label"].lower() else "chimney")
        q = [v / 1000 * (photo.width, photo.height)[n % 2] for n, v in enumerate(b["box"])]
        found.append([(q[0] - x0) / (x1 - x0), (q[1] - y0) / (y1 - y0), (q[2] - x0) / (x1 - x0), (q[3] - y0) / (y1 - y0)])
    found += [i["box"] for i in items if i["kind"] in ROOFTOPS]
    out = []
    for n, b in enumerate(found):
        if any(_over(b, o["box"]) > 0.4 for o in out) or b[3] - b[1] < 0.025 or len(out) >= MOST or not (-0.02 <= (b[0] + b[2]) / 2 <= 1.02):
            continue                                   # (outlined twice, or on the building next door)
        box = [x0 + b[0] * (x1 - x0), y0 + b[1] * (y1 - y0), x0 + b[2] * (x1 - x0), y0 + b[3] * (y1 - y0)]
        votes = _pick(vlm, _close(_boxed(photo, box), box, 1.2, 1.0, 1.2), THING, THINGS)
        out.append({"box": [round(float(v), 4) for v in b], "said": kinds[n] if n < len(kinds) else None, "votes": votes,
                    "is": verdict(votes)})
    return out


def standing(things: list, kind: str, count: int) -> list:
    """The boxes of the chimneys or dormers a photo has. Those the close-ups say are; but where the building's
    description counts `count` of them and the question about the roof alone found about as many, those it found
    (a chimney against the light is a "gable" from close by). A thin stroke is no chimney where the description has none, nor is a chimney a dormer there."""
    said = [t["box"] for t in things if t.get("said") == kind]
    sure = [t["box"] for t in things if t["is"] == kind
            and (count or (t["box"][2] - t["box"][0] > 0.012 if kind == "chimney" else t.get("said") != "chimney"))]
    return said if len(sure) < len(said) <= count + (count > 1) else sure


def base_of(vlm, photo, base: dict, full=None) -> dict:
    """A tower's base as the pixels have it (`podium.find`), looked at close up: with "votes" and what they say ("is"), and the same
    for the "entrance" outlined before it. `full`: the photo in its full size, for what is only a few pixels wide in `photo`."""
    votes = _pick(vlm, _close(_boxed(photo, base["box"]), base["box"], 0.3, 1.5, 0.3), BASE, BASES)
    out = dict(base, votes=votes, **{"is": verdict(votes)})
    if out["is"] == "base" and base.get("entrance"):
        full = full or photo
        box = [v * full.width / photo.width for v in base["entrance"]["box"]]
        votes = _pick(vlm, _close(_boxed(full, box), box, 0.6, 0.8, 0.3), HALL, HALLS)
        says = verdict(votes)
        out["entrance"] = dict(base["entrance"], votes=votes, **{"is": "round" if says == "straight" and base["entrance"].get("shaded") else says})
    return out


def settle(vlm, photo, facts: dict, read: dict, blocks: list, porches: list, items: list, base: dict | None = None, full=None) -> dict:
    """Every disagreement about a photo, asked: {"side": {...} | None, "ways": [...], "porches": [...]}, each with its
    "votes" and what they say. `blocks`, `porches` and `items` are the settled outlines (`massing`, `porches`, `front.framed`),
    `base` what the pixels have of a tower's base (`podium.find`), `full` the photo in its full size."""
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
    if base:
        out["base"] = base_of(vlm, photo, base, full)
    out["rooftop"] = rooftop(vlm, photo, facts["frame"], items)
    if may_be_wedge(parts) and 0.005 < x0 / photo.width and x1 / photo.width < 0.995:
        # (walls that run out of the photo only seem to run together)
        votes = _pick(vlm, photo, PLAN, PLANS)
        out["plan"] = {"votes": votes, "is": verdict(votes)}
    return out


def may_be_wedge(parts: list) -> bool:
    """Whether to ask for the building's plan: one of three storeys or more under a flat roof (or none seen), read as a box."""
    from .grid import _number
    main = max(parts, key=lambda p: _number(p.get("width_m") or p.get("share")) * _number(p.get("storeys")), default={})
    return _number(main.get("storeys")) >= 3 and str(main.get("roof")) in ("flat", "not_visible", "none") and \
        str(main.get("shape") or "box") == "box"


def without_side(blocks: list, k: int) -> list:
    """The outlined blocks without the k-th, a side wall."""
    return [b for n, b in enumerate(blocks) if n != k]


def drop_parts(read: dict, gone) -> list:
    """A reading's parts without those numbered `gone`, taken out of everything it lists part by part (changed in place)."""
    form = read["form"]
    form["parts"] = [p for n, p in enumerate(p for p in form.get("parts") or [] if isinstance(p, dict)) if n not in gone]
    for of, key in ((read, "roofs"), (read.get("looks") or {}, "parts")):
        if isinstance(of.get(key), list):
            of[key] = [v for n, v in enumerate(of[key]) if n not in gone]
    return form["parts"]


def reframed(settled: dict | None, facts: dict) -> dict | None:
    """The settled answers with their boxes as fractions of the building's frame as it is now, when the cut-out was
    put right after they were asked (`measure.put_right`)."""
    a, b = facts.get("frame_first"), facts.get("frame")
    if not settled or not a or a == b:
        return settled
    wide, high = max(1, b[2] - b[0]), max(1, b[3] - b[1])

    def moved(q):
        return [(q[0] * (a[2] - a[0]) + a[0] - b[0]) / wide, (q[1] * (a[3] - a[1]) + a[1] - b[1]) / high,
                (q[2] * (a[2] - a[0]) + a[0] - b[0]) / wide, (q[3] * (a[3] - a[1]) + a[1] - b[1]) / high]
    out = copy.deepcopy(settled)
    for name in ("rooftop", "porches"):
        for t in out.get(name) or []:
            t.update({k: moved(t[k]) for k in ("box", "roof") if isinstance(t.get(k), list) and len(t[k]) == 4})
    return out


def apply(settled: dict | None, read: dict, blocks: list, porches: list, items: list, roofs: list | None = None) -> dict:
    """What a photo's readings are once their disagreements are settled: {"read", "blocks", "porches", "items",
    "porch_boxes"}, copies where something changed. "porch_boxes": where the photo has porches, to score a build
    against ([] none, None when that is not settled: then it is not scored). `roofs`: which way each outlined
    block's roof runs in 3D (`measure.roof_ways`)."""
    settled = settled or {}
    roofs = list(roofs or []) if len(roofs or []) == len(blocks) else [{}] * len(blocks)
    read, blocks = copy.deepcopy(read), copy.deepcopy(blocks)
    form = read.get("form") or {}
    parts = [p for p in form.get("parts") or [] if isinstance(p, dict)]
    side = settled.get("side") or {}
    if side.get("is") == "side" and side["block"] < len(blocks):
        k = side["block"]
        gone = same_part(blocks, parts, k)
        blocks, roofs = without_side(blocks, k), without_side(roofs, k)
        if gone is not None:                           # the form has it as a part too
            if parts[gone].get("part") == "main":
                parts[1 if gone == 0 else gone - 1]["part"] = "main"
            parts = drop_parts(read, (gone,))
    for w in sorted(_measured(settled.get("ways") or [], blocks, parts, roofs), key=lambda w: _wide(blocks, w["block"])):  # the widest last
        if w["block"] >= len(blocks) or w["part"] >= len(parts):
            continue
        b, p, way = blocks[w["block"]], parts[w["part"]], w["is"]
        if way_of(b["roof"]) != way:
            b["roof"] = OUTLINED[way]
        seen = p.setdefault("roof_seen", {})
        if WAYS.get(seen.get("front_top")) != way:
            seen["front_top"] = TOPS[way]
        p["ridge"] = "parallel" if way == "x" else "perpendicular"
    if (settled.get("plan") or {}).get("is") == "wedge" and parts:
        from .compose import _main_index
        parts[_main_index(parts)]["shape"] = "wedge"
    if any(r.get("other") for r in roofs) and not all(r.get("other") for r in roofs):     # another building before or behind it
        from .massing import source_of
        source = source_of(blocks, parts) if parts else []
        stay = {s for s, r in zip(source, roofs) if not r.get("other")}
        blocks = [b for b, r in zip(blocks, roofs) if not r.get("other")]
        drop_parts(read, [k for k in range(len(parts)) if k not in stay])
    if settled.get("rooftop") is not None:             # only the chimneys and dormers that are, and as many built
        items = [i for i in items if i["kind"] not in ROOFTOPS]
        for kind in ROOFTOPS:
            count = form.get(kind + "s")
            real = standing(settled["rooftop"], kind, count if isinstance(count, int) else 0)
            items += [{"kind": kind, "box": list(b), "part": "roof", "colour": "", "sure": True} for b in real]
            if real or any(t["is"] not in (kind, None) for t in settled["rooftop"]) and not any(kind in t["votes"] for t in settled["rooftop"]):
                form[kind + "s"] = len(real)
            if kind == "dormer":                       # one traced as a gable too is built once
                items = [i for i in items if i["kind"] != "gable" or not any(min(_over(b, i["box"]), _over(i["box"], b)) > 0.5 for b in real)]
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


def _measured(ways: list, blocks: list, parts: list, roofs: list) -> list:
    """The settled roof directions with what the 3D points show: a slope they see is one, whatever the answers
    say; an upright wall (a parapet's, a dormer's too) decides only where the answers were split."""
    from .massing import source_of
    out = {w["block"]: dict(w) for w in ways}
    for n, (b, src) in enumerate(zip(blocks, source_of(blocks, parts) if parts and blocks else [])):
        way, asked = roofs[n].get("way"), out.get(n)
        if way is None or "tower" in (b["block"], parts[src].get("part")):
            continue
        said = {way_of(b["roof"]), WAYS.get((parts[src].get("roof_seen") or {}).get("front_top"))}
        if way == "x" and "z" in said or way == "z" and asked and verdict(asked.get("votes") or [None]) is None:
            out[n] = {"block": n, "part": src, "is": way}
    return list(out.values())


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
