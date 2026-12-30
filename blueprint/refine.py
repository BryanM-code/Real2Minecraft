"""The check-and-correct loop: a build is compared with its photo and corrected, one change at
a time, until nothing more helps.

A build has the photo's windows, doors and garage doors where the photo has them
(`facade.place_openings`), what the drawing of its front shows (`front`), and lists what its form asked that it could not build
("conflicts"). It is drawn through the photo's own camera (`camera`) and measured against the
photo (`score`): outline, proportions, roof line, each part's roof line, windows and doors,
colours, porches and shutters. The vision model is never shown a build: beside a render it describes the render, and
it rates nearly every build 8 or 9 of 10. It is only asked about the photo.

1. The fit (`fit_shape`): the camera and the building's height, depth and width, fitted
   together to the photo's outline. Done for the building's parts as read and for its blocks as
   outlined on the photo (`massing`); the one that matches the photo is kept.
2. The photo-only check (`check_round`): the vision model answers questions about the photo
   alone for each of the build's parts (its roof, level, storeys, garage doors...), twice with
   the choices reversed, and the code compares the answers with the build. Parts it says are not
   there, where the outlines count fewer too (`absent`), are left out and the building built again,
   and that build is kept unless it matches the photo worse.
3. Rounds of corrections (`edits`) the measures or the build's conflicts point to. Each is
   built and judged by the measures it should move (`AFFECTS`), and the best one kept.

Corrections exist only in the builder's terms. Ones that hit a limit ("limits") and ones that
changed no block ("no_effect") are logged per photo; `summary` counts them over a run.

Steps, from the repository's root (`measure` runs in between, in r2m_measure):

    r2m_vlm\\Scripts\\python -m blueprint.refine prepare PHOTOS --out DIR [--model qwen3.8-27b]   read, find the building
    r2m_vlm\\Scripts\\python -m blueprint.refine roofs PHOTOS --out DIR                          ask the roof questions again
    r2m_vlm\\Scripts\\python -m blueprint.refine looks PHOTOS --out DIR                          ask what the parts look like again
    r2m_vlm\\Scripts\\python -m blueprint.refine draw PHOTOS --out DIR                           outline the front again
    r2m_vlm\\Scripts\\python -m blueprint.refine settle PHOTOS --out DIR                        settle where the readings disagree again
    r2m_vlm\\Scripts\\python -m blueprint.refine run PHOTOS --out DIR [--rounds 8] [--model qwen3.8-27b]
    r2m_vlm\\Scripts\\python -m blueprint.refine judge PHOTOS --out DIR                          first build against final
    r2m_vlm\\Scripts\\python -m blueprint.refine summary --out DIR

PHOTOS are photo files or folders of <id>/photo.jpg.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

# a correction the measures found is kept when the measures it should move gain this much ...
OWN_GAIN = 0.02
# ... and all of them together lose no more than this
TOTAL_LOSS = -0.01
# which measures each correction should move, and is judged by: a wing's height by the roof lines, not by
# whether the windows happen to line up better
SHAPE = ("outline", "proportions", "roof_line", "sections", "plan")
AFFECTS = {"garage_doors": ("garages", "doors"), "windows": ("windows",), "window_style": ("windows",),
           "share": SHAPE + ("windows",)}
# a correction the photo-only check asks for (`vision.check`, asked twice, its answers kept where
# both agree) is kept unless the measures find it this much worse. On builds rendered as their
# own photos (`calibrate synthetic`, 50 buildings of 21 kinds) the measures told right corrections
# from wrong ones well; on the 50 real photos hardly (losing at most 0.005 they kept 10 of 16
# right corrections and 69 of 117 wrong ones; at most 0.05, 14 and 96): a stricter rule would
# only drop right corrections, the answers' own accuracy decides. A drastic one (a part removed, the build mirrored) must not lose more than STRICT_GAIN
CHECK_GAIN = -0.05
STRICT_GAIN = -0.005
# ... and a part's level the photo's answer and its doors agree on (`facade.levels`: two signals
# from the photo) unless they find it this much worse: on real photos a silhouette judges levels
# worst (bushes hide the walls' feet, the ground slopes, the photo's perspective is not the
# render's; a split-level house's right level measured 0.065 worse), against a camera error
# alone (right level changes measured no worse in 96% of the buildings above)
DOORS_GAIN = -0.1
# kinds whose windows and doors are not boxed one by one (there they are too
# many, or not windows: on a 9-storey pagoda it drew a grid that is not there, in 80 s)
UNBOXED_KINDS = ("skyscraper", "stadium", "parking", "pavilion", "greenhouse", "mosque_temple", "lighthouse", "windmill")
BOXED_STOREYS = 6           # and none taller than this
BOXES_LIMIT = 2600          # tokens: about 75 boxes


def boxed(read: dict) -> bool:
    """Whether a building's windows are few enough to box one by one."""
    from .compose import kind_of
    storeys = [int(p.get("storeys") or 1) for p in ((read.get("form") or {}).get("parts") or [])
               if isinstance(p, dict) and str(p.get("storeys") or 1).isdigit() and p.get("part") != "tower"]
    return kind_of(read.get("kind")) not in UNBOXED_KINDS and max(storeys, default=1) <= BOXED_STOREYS


def stem_of(p: Path) -> str:
    return p.parent.name if p.name == "photo.jpg" else p.stem


def photos_of(paths) -> list:
    """Photos, a folder holding photo.jpg, or a folder of <id>/photo.jpg folders."""
    out = []
    for p in paths:
        if p.is_dir():
            out += [p / "photo.jpg"] if (p / "photo.jpg").is_file() else sorted(p.glob("*/photo.jpg"))
        else:
            out.append(p)
    return out


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


# --- prepare: the photo's reading, its building's pixels, windows and doors --------------------

# what the roof pass shows of each part (`vision.part_view`). The whole photo: on the 50 test
# photos a close-up of each part read the main blocks' front tops 38 of 48 (the photo 37) and
# their pitch 13 of 21 (14), and the parts it read differently no better (10 of 18 tops, 2 of 8
# pitches against 10 and 3); a red box round the part, 38 and 14, 11 and 5, but more gables rising
# from an eave that is not there; the builds came out the same (roofs 138, 137, 137 of 157)
ROOF_VIEW = "full"


def prepare(path: Path, out: Path, vlm, seg, roof_view: str = ROOF_VIEW) -> dict:
    """The local model's reading (`describe.run_read`), the main building's box and visible
    side, its windows and doors (`boxed` buildings only), and its pixels;
    saved as <stem>.read.json, <stem>.photo.json and _work/<stem>/ (photo, masks, white.png
    for MapAnything)."""
    from PIL import Image

    from . import segment, vision
    from .describe import photo, run_read
    stem = stem_of(path)
    work = out / "_work" / stem
    work.mkdir(parents=True, exist_ok=True)
    image = photo(path)
    read = _json(out / f"{stem}.read.json")
    if read is None:
        read = {"photo": str(path), "mode": "read", **run_read(*vlm, image)}
        (out / f"{stem}.read.json").write_text(json.dumps(read, indent=1, ensure_ascii=False), encoding="utf-8")
    t = time.time()
    loc = vision.locate(vlm, image)
    ops = {"boxes": [], "complete": False, "text": ""}
    if boxed(read):
        ops = vision.openings(vlm, image, BOXES_LIMIT)
    lab = segment.labels(seg, image)
    sb = segment.main_building(lab, loc["box"])
    rgb = np.array(image)
    image.save(work / "photo.png")
    Image.fromarray(lab.astype(np.uint8)).save(work / "labels.png")
    Image.fromarray((sb["mask"] * 255).astype(np.uint8)).save(work / "mask.png")
    Image.fromarray((sb["occluders"] * 255).astype(np.uint8)).save(work / "occluders.png")
    Image.fromarray(np.where(sb["mask"][..., None], rgb, 255).astype(np.uint8)).save(work / "white.png")
    info = {k: sb.get(k) for k in ("box", "frame", "share", "ok", "occluded")}
    (work / "seg.json").write_text(json.dumps(info), encoding="utf-8")
    facts = {"id": stem, "photo": str(path), "size": [image.width, image.height], "locate": loc, **info,
             "openings": ops["boxes"], "openings_complete": ops["complete"], "openings_text": ops["text"][-300:],
             "seconds": round(time.time() - t, 1)}
    (out / f"{stem}.photo.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
    if "roofs" not in read:                            # after the segmentation: a part's view needs its pixels
        add_roofs(read, vlm, image, out / f"{stem}.read.json", sb["mask"], roof_view)
    if "looks" not in read:
        add_looks(read, vlm, image, out / f"{stem}.read.json")
    if facts["ok"] and not (out / f"{stem}.drawing.json").is_file():
        add_drawing(stem, out, vlm)
    if facts["ok"] and not (out / f"{stem}.outlines.json").is_file():
        add_outlines(stem, out, vlm)
    if facts["ok"] and not (out / f"{stem}.settled.json").is_file():
        add_settled(stem, out, vlm)
    if facts["ok"] and not (out / f"{stem}.grand.json").is_file():
        add_grand(stem, out, vlm)
    return facts


def add_grand(stem: str, out: Path, vlm) -> dict | None:
    """What the entrance front of a grand building shows (`grand.ask`), saved as <stem>.grand.json; None for others."""
    from PIL import Image

    from . import grand
    read = _json(out / f"{stem}.read.json") or {}
    if not grand.asked_of(read):
        return None
    got = grand.ask(vlm, Image.open(out / "_work" / stem / "photo.png").convert("RGB"))
    (out / f"{stem}.grand.json").write_text(json.dumps(got, indent=1), encoding="utf-8")
    return got


def outlines_of(stem: str, out: Path, read: dict, facts: dict, size) -> tuple:
    """(blocks, porches, front items) as outlined on a prepared photo, cleaned up (`massing.settle`, `porches.settle`, `front.framed`)."""
    from PIL import Image

    from . import massing, porches
    from .front import framed
    outlines, drawing = _json(out / f"{stem}.outlines.json") or {}, _json(out / f"{stem}.drawing.json") or {}
    work = out / "_work" / stem
    # (the cut-out as it was when the blocks were numbered: `measure.put_right`)
    mask = np.array(Image.open(work / ("first.png" if (work / "first.png").is_file() else "mask.png"))) > 127
    where = (_json(out / f"{stem}.measure.json") or {}).get("items") or []      # where each was measured in 3D (`measure.fronts`)
    if len(where) == len(drawing.get("items") or []):
        drawing = dict(drawing, items=[dict(i, spot=s) for i, s in zip(drawing["items"], where)])
    stands = porches.settle(outlines.get("porches"), facts["frame"], size)
    x0, y0, x1, y1 = facts["frame"]
    ground = [[(p["box"][q] * (x1 - x0) + x0) / size[0] if q % 2 == 0 else (p["box"][q] * (y1 - y0) + y0) / size[1] for q in range(4)]
              for p in stands if p["what"] != "balcony"]
    doors = [[v / 1000.0 for v in o["box"]] for o in facts.get("openings") or [] if "door" in str(o.get("label"))]
    return (massing.to_ground(massing.settle(outlines.get("blocks"), mask), ground, doors, y1 / size[1]), stands,
            framed(drawing, facts["frame"], size))


def add_settled(stem: str, out: Path, vlm) -> dict:
    """What the photo shows where its readings disagree (`arbiter.settle`), saved as <stem>.settled.json."""
    from PIL import Image

    from . import arbiter
    t = time.time()
    photo = Image.open(out / "_work" / stem / "photo.png").convert("RGB")
    read, facts = _json(out / f"{stem}.read.json") or {}, _json(out / f"{stem}.photo.json") or {}
    outlines = outlines_of(stem, out, read, facts, photo.size)
    base, full = base_of(stem, out, read, facts, photo, *outlines), None
    if base and Path(facts.get("photo") or "").is_file():
        from PIL import ImageOps
        full = ImageOps.exif_transpose(Image.open(facts["photo"])).convert("RGB")
    got = arbiter.settle(vlm, photo, facts, read, *outlines, base, full)
    got["seconds"] = round(time.time() - t, 1)
    (out / f"{stem}.settled.json").write_text(json.dumps(got, indent=1), encoding="utf-8")
    return got


def add_outlines(stem: str, out: Path, vlm) -> dict:
    """What the model outlines as the building's blocks and its porches (`massing.ask_outlines`), saved as
    <stem>.outlines.json."""
    from PIL import Image

    from .massing import ask_outlines
    t = time.time()
    got = ask_outlines(vlm, Image.open(out / "_work" / stem / "photo.png").convert("RGB"))
    got["seconds"] = round(time.time() - t, 1)
    (out / f"{stem}.outlines.json").write_text(json.dumps(got, indent=1), encoding="utf-8")
    return got


def add_drawing(stem: str, out: Path, vlm) -> dict:
    """The drawing of a prepared photo's front (`drawing.draw`), saved as <stem>.drawing.json."""
    from PIL import Image

    from . import drawing
    t = time.time()
    work = out / "_work" / stem
    facts = _json(out / f"{stem}.photo.json") or {}
    mask = np.array(Image.open(work / "mask.png")) > 127
    d = drawing.draw(vlm, Image.open(work / "photo.png").convert("RGB"), facts.get("openings") or [], mask)
    d["seconds"] = round(time.time() - t, 1)
    (out / f"{stem}.drawing.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    return d


# --- run: the loop ------------------------------------------------------------------------------

def add_roofs(read: dict, vlm, image, path: Path, mask=None, view: str = "full") -> dict:
    """The roof pass on a reading, saved with it."""
    t = time.time()
    read["roofs"] = roof_pass(vlm, image, read, mask, view)
    read["roofs_view"] = view if mask is not None else "full"
    read["seconds_roofs"] = round(time.time() - t, 1)
    path.write_text(json.dumps(read, indent=1, ensure_ascii=False), encoding="utf-8")
    return read


def look_names() -> dict:
    """{name: what it is} of the features the checklist asks about: every one the builder has that
    a photo either shows or does not."""
    from .styles import FEATURES
    skip = ("gables", "eaves", "units", "crown", "towers", "tiers", "podium")          # not yes or no: the form's
    return {k: v[1] for k, v in FEATURES.items() if k not in skip}


def add_looks(read: dict, vlm, image, path: Path) -> dict:
    """What each part looks like (`vision.part_look`) and the features the photo shows
    (`vision.checklist`), written into a reading as "looks" and saved."""
    from . import vision
    t = time.time()
    parts = [p for p in ((read.get("form") or {}).get("parts") or []) if isinstance(p, dict)]
    n = len(parts)
    read["looks"] = {"parts": [vision.part_look(vlm, image, vision.part_words(n, k, str(p.get("part") or "wing").lower()))
                               for k, p in enumerate(parts)],
                     "features": vision.checklist(vlm, image, look_names())}
    read["seconds_looks"] = round(time.time() - t, 1)
    path.write_text(json.dumps(read, indent=1, ensure_ascii=False), encoding="utf-8")
    return read


PITCHED_TOPS = ("triangle", "eave", "both")


def form_front(p: dict) -> str | None:
    """What a form part says tops its front wall, in the roof pass's words."""
    roof = str(p.get("roof") or "").lower()
    if roof == "flat":
        return "flat"
    if roof == "cross_gable":
        return "both"
    if roof in ("gable", "hip", "gambrel", "mansard", "shed", "barrel", "butterfly", "clipped_gable"):
        return "triangle" if p.get("ridge") == "perpendicular" else "eave"
    return "other" if roof else None


def settle_front(vlm, photo, which: str, seen: str | None, form: str | None) -> str | None:
    """A part's front top where the roof pass and the form disagree on a flat roof against a
    pitched one: a yes / no question decides (`vision.ROOF_CHECKS`); where its two askings
    differ, the pass's answer stands. (The same for a gable rising from the eave fixed two of the
    test photos' main blocks and broke two.)"""
    from . import vision
    if (seen in PITCHED_TOPS and form == "flat") or (seen == "flat" and form in PITCHED_TOPS):
        yes = vision.roof_yes(vlm, photo, which, "slope")
        if yes is not None:
            return (seen if seen != "flat" else form) if yes else "flat"
    return seen


def roof_pass(vlm, photo, read: dict, mask=None, view: str = "full") -> list:
    """Each part's roof as the photo shows it, one concrete question at a time
    (`vision.ROOF_QUESTIONS`): what tops its front wall, what closes its ends, how steep its
    slopes are, where a gable rising from its eave stands; a tower's top (`settle_front` where
    the front top contradicts the form's), each part shown as `view` says (`vision.part_view`:
    the whole photo, a close-up of the part, or the photo with a box round it; `mask` is the
    building's pixels). Written into the reading's form parts as "roof_seen"
    (compose takes what `compose.ROOF_TRUST` says it reads better than the form; "front_first":
    the pass's own answer where the tie-break changed it) and returned, a dict a part."""
    from . import vision
    form = read.get("form") if isinstance(read.get("form"), dict) else {}
    parts = [p for p in form.get("parts") or [] if isinstance(p, dict)]
    out = []
    for k, p in enumerate(parts):
        role = str(p.get("part") or "wing").lower()
        image, which = vision.part_view(photo, mask, parts, k, role, view)
        seen = {}
        if role == "tower":
            seen["tower_top"] = vision.roof_question(vlm, image, which, "tower_top")
        else:
            first = vision.roof_question(vlm, image, which, "front_top")
            seen["front_top"] = settle_front(vlm, image, which, first, form_front(p))
            if seen["front_top"] != first:
                seen["front_first"] = first
            if seen["front_top"] in PITCHED_TOPS:
                seen["ends"] = vision.roof_question(vlm, image, which, "ends")
                seen["pitch"] = vision.roof_question(vlm, image, which, "pitch")
            if seen["front_top"] == "both":
                seen["cross_at"] = vision.roof_question(vlm, image, which, "cross_at")
        p["roof_seen"] = {key: v for key, v in seen.items() if v}
        out.append(p["roof_seen"])
    return out


def base_of(stem: str, out: Path, read: dict, facts: dict, photo, blocks: list, stands: list, items: list) -> dict | None:
    """The wide base a prepared photo's tower seems to stand on (`podium.find`), with what is outlined before it."""
    from PIL import Image

    from . import podium
    x0, y0, x1, y1 = facts["frame"]
    things = [p["box"] for p in stands if p["what"] != "balcony"] + [i["box"] for i in items if i["kind"] == "porch_roof"]
    things = [[x0 + b[0] * (x1 - x0), y0 + b[1] * (y1 - y0), x0 + b[2] * (x1 - x0), y0 + b[3] * (y1 - y0)] for b in things]
    work = out / "_work" / stem
    return podium.find(str(read.get("kind") or ""), blocks, np.array(photo), np.array(Image.open(work / "mask.png")) > 127,
                       np.array(Image.open(work / "labels.png")), things)


def trusted_measure(out: Path, stem: str, facts: dict | None) -> dict | None:
    """MapAnything's measurement when the building was segmented cleanly, with the frame's
    height / width for when its size fails; else None (typical sizes)."""
    m = _json(out / f"{stem}.measure.json")
    if not m or not m.get("cutout") or not 2.0 <= m.get("height_m", 0) <= 600:
        return None
    if facts and facts.get("frame"):
        x0, y0, x1, y1 = facts["frame"]
        m["mask_aspect"] = (y1 - y0) / max(1, x1 - x0)
    return m


def evaluate(state: dict, ctx: dict) -> dict:
    """Compose a state, put the photo's windows, doors and garage doors where the photo has
    them (`placed`), build, render (the build,
    what each block is, which part it belongs to) and measure; the conflicts are what the
    form asked that the build could not do."""
    from .compose import compose
    bp = compose(state["form"], state["style"], state["kind"], ctx["measure"], adjust=state["adjust"],
                 colours=ctx.get("colours"))
    return evaluate_bp(bp, ctx, state)


def evaluate_bp(bp: dict, ctx: dict, state: dict | None = None, place: bool = True) -> dict:
    """`evaluate` of a blueprint: with `place` the photo's openings replace its own."""
    from . import score
    from .build import build
    from .facade import fractions
    from .camera import picture
    conflicts = list((bp.get("meta") or {}).get("conflicts") or [])
    if (bp.get("meta") or {}).get("staged"):           # a tower from its own outline has its openings
        from .spec import load
        bp, place = load(bp), False
    if place and (ctx.get("boxes") or ctx.get("openings3d") or ctx.get("items")):
        meta = bp.get("meta")
        bp, notes = placed(bp, ctx)
        bp["meta"] = meta
        conflicts += notes["grown"] + notes["lost"]
    if place:
        from . import grand
        from .spec import load
        bp = grand.finish(load(bp), ctx.get("grand"), ctx.get("lift") or 0.0, ((ctx.get("exact") or {}).get("wall")))
    b = build(bp)
    key = hashlib.md5(b["shape"].tobytes() + b["material"].tobytes() + str(b["dims"]).encode()).hexdigest()
    pic = picture(b, ctx["camera"], ctx["size"])
    bf = score.build_facts(pic["rgba"], pic["labels"], pic["parts"], len(b["parts"])) if pic else None
    pf = ctx["photo_facts"]
    if bf is not None and pf is not None and pf.get("openings") and ctx.get("stand") and ctx.get("camera"):
        from .facade import aligned                    # (a window is where it should be on its wall: walls count apart)
        move = aligned(bp, b, ctx["camera"], ctx["stand"])
        pf = dict(pf, openings={k: [move(q, False) for q in v] for k, v in pf["openings"].items()})
    if bf is not None and pf is not None and pf.get("openings3d") is not None:
        bf["openings3d"] = fractions(bp, b, ctx.get("side"))
    if bf is not None and pf is not None and pf.get("plan"):
        boxes = [m for m in bp["masses"] if m.get("shape", "box") == "box"] or bp["masses"]
        wx = max(m["x"] + m["w"] for m in boxes) - min(m["x"] for m in boxes)
        dz = max(m["z"] + m["d"] for m in boxes) - min(m["z"] for m in boxes)
        bf["plan"] = dz / max(wx, 1)
    if bf is not None and pf is not None and pf.get("porches") is not None:
        from .porches import seen
        bf["porches"] = seen(bp, b, ctx["camera"])
        front = [o for o in bp["openings"] if o["kind"] == "window" and o["side"] == "south"]
        bf["shutters"] = sum(bool(o.get("shutters")) for o in front) / len(front) if front else None
    scores = score.compare(pf, bf) if bf is not None and pf is not None else {}
    return {"state": state, "bp": bp, "build": b, "key": key, "rgba": pic["rgba"] if pic else None, "scores": scores,
            "measured": scores["total"][0] if scores else None, "conflicts": conflicts,
            "diag": score.diagnose(pf, bf) if scores else {}}


STEPPED = re.compile(r"(?<!no )(?<!not a )(?<!without )(crow-?)?stepped gable", re.I)


def placed(bp: dict, ctx: dict) -> tuple:
    """A blueprint with the photo's openings: its boxes seen through the photo's camera, else where
    MapAnything put them."""
    from . import front
    from .facade import place_openings, place_openings_3d, show_garages
    if ctx.get("items") and ctx.get("gables"):
        bp, _ = front.add_gables(bp, ctx["items"], ctx["camera"])
    if ctx.get("boxes"):
        bp, notes = place_openings(bp, ctx["boxes"], ctx["camera"], ctx.get("side"), ctx.get("garages", True),
                                   ctx.get("lofts", False), ctx.get("stand"), ctx.get("plan"))
    elif ctx.get("openings3d"):
        bp, notes = place_openings_3d(bp, ctx["openings3d"], ctx.get("side"), ctx.get("garages", True))
    else:                                              # too many to box: compose's own rows of them
        notes = {"grown": [], "lost": []}
    if ctx.get("items") and ctx.get("camera"):
        bp, more = front.draw_on(bp, ctx["items"], ctx["camera"], ctx.get("bays", True), ctx.get("walls"),
                                 ctx.get("stand"), ctx.get("counted") or (), (ctx.get("plan") or {}).get("fronts"))
        notes = dict(notes, drawn=more)
    if ctx.get("porches") is not None and ctx.get("camera"):
        from . import porches
        from .build import build
        from .spec import load
        bp = load(bp)
        notes = dict(notes, porches=porches.put(bp, build(bp), ctx["porches"], ctx["camera"], ctx.get("has") or {},
                                                 ctx.get("spans"), ctx.get("trim"), ctx.get("plan") and dict(ctx["plan"], items=ctx.get("items") or [])))
        bp = load(bp)
    show_garages(bp)
    return bp, notes


def view(res: dict):
    """The build as the photo's camera sees it, on a plain background, cropped."""
    from PIL import Image

    from .render import finish
    from .vision import SIDE
    return finish(Image.fromarray(res["rgba"]), SIDE)


def _scores(res: dict) -> dict:
    from .score import summary
    return summary(res["scores"]) if res.get("scores") else {}


def _spot_of(box: list, facts: dict, size) -> int | None:
    """Which of the photo's openings a box in fractions of the building's frame is: its number in the list `measure` places."""
    x0, y0, x1, y1 = facts["frame"]
    mid = ((x0 + (box[0] + box[2]) / 2 * (x1 - x0)) / size[0] * 1000, (y0 + (box[1] + box[3]) / 2 * (y1 - y0)) / size[1] * 1000)
    far = [(abs((o["box"][0] + o["box"][2]) / 2 - mid[0]) + abs((o["box"][1] + o["box"][3]) / 2 - mid[1]), k) for k, o in enumerate(facts["openings_all"])]
    return min(far)[1] if far and min(far)[0] < 15 else None


def context(stem: str, out: Path, gone=()) -> tuple:
    """(ctx, photo, read): what `evaluate` measures builds of one prepared photo with: its
    measures (`score.photo_facts`, and its openings on the building when MapAnything placed
    them), its measurement, and the photo's camera (`camera`) to draw builds with. `gone`: the numbers of
    the reading's parts to leave out (`absent`)."""
    from PIL import Image

    from . import arbiter, camera, facade, grid, podium, score, segment
    from .compose import SLENDER
    read = _json(out / f"{stem}.read.json")
    facts = _json(out / f"{stem}.photo.json") or {}
    work = out / "_work" / stem
    photo = Image.open(work / "photo.png").convert("RGB")
    facts["openings_all"] = facts.get("openings") or []
    facts["openings"] = facade.once(facts.get("openings"), photo.size)
    measure = trusted_measure(out, stem, facts)
    settled = _json(out / f"{stem}.settled.json")
    base = podium.sure(settled) if facts.get("ok") else None
    if base:                                           # its building is as wide as the base its tower stands on
        facts = podium.widened(facts, base)
    now = None                                         # its outlines and its reading, their disagreements settled
    if facts.get("ok") and read:
        now = arbiter.apply(arbiter.reframed(settled, facts), read, *outlines_of(stem, out, read, facts, photo.size),
                            (measure or {}).get("roofs"))
        read = now["read"]
        if gone:
            arbiter.drop_parts(read, gone)
        mask = np.array(Image.open(work / "mask.png")) > 127
        grid.count(read, now["blocks"], np.array(photo), podium.without(mask, base) if base else mask)
    pf = None
    if facts.get("ok"):
        seg = {"mask": np.array(Image.open(work / "mask.png")) > 127,
               "occluders": np.array(Image.open(work / "occluders.png")) > 127, "frame": facts["frame"]}
        boxes = facts.get("openings") or []
        whole = dict(seg, mask=seg["mask"] | podium.pixels(np.array(Image.open(work / "labels.png")), base)) if base else seg
        pf = score.photo_facts(np.array(photo), whole, boxes if (facts.get("openings_complete") or len(boxes) >= 3)
                               else None)
    side = ((facts or {}).get("locate") or {}).get("side", "none")
    openings3d = (measure or {}).get("openings") or None
    if openings3d and not facts.get("openings_complete"):
        # an answer cut off part-way lists the windows of part of the building: its doors only
        openings3d = [o for o in openings3d if "door" in str(o.get("label"))] or None
    garages = has_garages((read or {}).get("form") or {})
    frame_boxes = None
    if pf is not None and pf.get("openings"):
        if not garages:                                # the reading says it has none (`facade.kind_of`)
            for b in pf["openings"]["garage"]:
                pf["openings"]["door" if b[3] - b[1] >= 1.4 * (b[2] - b[0]) and b[3] > 0.88 else "window"].append(b)
            pf["openings"]["garage"] = []
        frame_boxes = [{"label": k, "box": b, "spot": _spot_of(b, facts, photo.size)} for k, bs in pf["openings"].items() for b in bs
                       if facts.get("openings_complete") or k == "door"] or None
    if pf is not None and measure and side in ("left", "right") and float(measure.get("corner_view_deg", 0)) >= 15 \
            and float(measure.get("depth_m", 0)) <= 1.3 * float(measure.get("width_m", 1)):
        # the photo sees a side wall: MapAnything's depth over width (compose keeps its front then)
        pf["plan"] = float(measure["depth_m"]) / max(float(measure["width_m"]), 1e-3)
    boxes = facts.get("openings") or []
    colours = None
    if facts.get("ok"):
        colours = segment.part_colours(np.array(photo), seg["mask"] & ~seg["occluders"],
                                       [p for p in ((read or {}).get("form") or {}).get("parts") or [] if isinstance(p, dict)],
                                       score.boxes_mask(boxes, seg["mask"].shape))
    grid.own_colours(colours, [p for p in ((read or {}).get("form") or {}).get("parts") or [] if isinstance(p, dict)])
    cam = camera.from_measure(side, measure)
    if measure and float(measure.get("slender") or 0) >= SLENDER:
        # at a corner its width in the photo is its front and its side together
        yaw, plan = math.radians(abs(cam["yaw"])), float(measure.get("depth_m") or 0) / max(float(measure["width_m"]), 1e-3)
        measure = dict(measure, slender=measure["slender"] * (math.cos(yaw) + max(0.6, min(1.5, plan)) * math.sin(yaw)))
    ctx = {"measure": measure, "colours": colours, "photo_facts": pf, "camera": cam, "size": 512,
           "openings3d": openings3d, "boxes": frame_boxes, "side": side if side in ("left", "right") else None, "garages": garages,
           "items": None, "gables": False, "aspect": photo.width / photo.height,
           "bays": bool((((read or {}).get("looks") or {}).get("features") or {}).get("bay_windows", True))}
    from . import grand
    form, looks = (read or {}).get("form") or {}, ((read or {}).get("looks") or {}).get("parts") or []
    seen = _json(out / f"{stem}.grand.json")
    if form and seen and now and grand.fronted(seen) and not grand.low(now.get("porches"), now["blocks"]):
        form["grand"], ctx["grand"] = dict(seen, straight=ctx["side"] is None), seen
        ctx["lift"] = grand.raised(now["blocks"], facts.get("frame"), photo.height)
    if form and now and facts.get("ok"):
        from . import stages
        if base:
            form["podium"] = base
        stages.put(form, str((read or {}).get("kind") or ""), now["blocks"], np.array(photo), np.array(Image.open(work / "mask.png")) > 127,
                   np.array(Image.open(work / "labels.png")), base)
    if form and not form.get("gables") and STEPPED.search(str((read or {}).get("description") or "")):
        form["gables"] = "stepped"                     # (not every kind's form asks)
    ctx["walls"] = {f"p{k}": [w for w in (p.get("wall") or form.get("wall"), (looks[k] if k < len(looks) else {}).get("wall")) if w]
                    for k, p in enumerate(p for p in form.get("parts") or [] if isinstance(p, dict))}
    ctx["counted"] = grid.masses(form)
    drawing = _json(out / f"{stem}.drawing.json")
    if drawing and facts.get("ok") and drawing.get("items"):
        features = ((read or {}).get("looks") or {}).get("features") or {}
        ctx["items"] = [i for i in now["items"]
                        # outlined shutters count when a reading says the building has them
                        if i["kind"] != "shutter" or form.get("shutters") or features.get("shutters")]
        ctx["lofts"] = str((read or {}).get("kind")) == "barn"
    outlines = _json(out / f"{stem}.outlines.json")
    if outlines and facts.get("ok"):
        from . import massing
        mask = np.array(Image.open(work / "mask.png")) > 127
        clear = mask & ~(np.array(Image.open(work / "occluders.png")) > 127)
        ctx["porches"] = now["porches"]
        ctx["trim"] = form.get("trim_colour")
        ctx["has"] = ((read or {}).get("looks") or {}).get("features") or {}
        ctx["blocks"] = now["blocks"]
        if pf is not None and now["porch_boxes"] is not None:
            pf["porches"] = now["porch_boxes"]
        drawn, windows = [i for i in now["items"] if i["kind"] == "shutter"], len((pf or {}).get("openings", {}) and
                                                                                   pf["openings"]["window"] or [])
        # (outlined where no reading has them, or the other way round: not settled, and not scored)
        if pf is not None and windows and drawing and bool(drawn) == bool(form.get("shutters") or ctx["has"].get("shutters")):
            pf["shutters"] = min(1.0, len(drawn) / (2.0 * windows))
        x0, y0, x1, y1 = facts["frame"]
        for b in ctx["blocks"]:                        # its front wall in the building's frame
            b["at"] = [((b.get("whole") or b["span"])[0] * photo.width - x0) / (x1 - x0), (b["wall"][1] * photo.height - y0) / (y1 - y0),
                       ((b.get("whole") or b["span"])[1] * photo.width - x0) / (x1 - x0), (b["wall"][3] * photo.height - y0) / (y1 - y0)]
        same_walls(read, ctx["blocks"], now["items"])
        if len(ctx["blocks"]) == sum(isinstance(p, dict) for p in form.get("parts") or []):
            ctx["stand"] = [b["at"] for b in ctx["blocks"]]     # where the photo has each part's front wall
        ctx["exact"] = massing.colours(np.array(photo), clear, ctx["blocks"], score.boxes_mask(boxes, mask.shape))
        grid.own_colours(ctx["exact"], ctx["blocks"])
    return ctx, photo, read


def same_walls(read: dict, blocks: list, items: list) -> None:
    """Each part's wall as most readings have it (changed in place): where the question about the part's looks gives
    another material than the form gives the building, and the walls outlined on the part's block are the form's, the
    form's stands (a tower in shadow is no other stone)."""
    from .massing import source_of
    form, looks = read.get("form") or {}, (read.get("looks") or {}).get("parts") or []
    parts = [p for p in form.get("parts") or [] if isinstance(p, dict)]
    said = form.get("wall") if isinstance(form.get("wall"), dict) else {}
    if not said.get("material") or not blocks or len(looks) != len(parts):
        return
    for b, src in zip(blocks, source_of(blocks, parts)):
        wall, area = looks[src].get("wall") or {}, Counter()
        if not wall or parts[src].get("wall") or wall.get("material") == said["material"]:
            continue
        x0, y0, x1, y1 = b["at"]
        for i in items:
            if i["kind"] == "wall" and i.get("material"):
                q = i["box"]
                area[i["material"]] += max(0.0, min(x1, q[2]) - max(x0, q[0])) * max(0.0, min(y1, q[3]) - max(y0, q[1]))
        if area[said["material"]] > 0.6 * sum(area.values()):
            looks[src]["wall"] = dict(said)


TOWER = 10               # a building of as many storeys is measured from too far below for its plan


def as_outlined(state: dict, ctx: dict, measured: bool = True) -> tuple:
    """(state, ctx) with the building's parts as its blocks are outlined on the photo (`massing`), each with
    its own colours, and (`measured`) where the 3D measurement has their front walls when those stand in
    steps; (None, None) when there are no outlines to use."""
    from . import grid, massing
    measured = measured and max((int(p.get("storeys") or 1) for p in state["form"].get("parts") or [] if isinstance(p, dict)), default=1) < TOWER
    form = massing.outlined(state["form"], ctx.get("blocks") or [], ctx["aspect"], (ctx.get("measure") or {}).get("fronts") if measured else None,
                            float((ctx.get("measure") or {}).get("depth_m") or 0) if ctx.get("side") else 0.0)
    if form is None:
        return None, None
    walls = ctx.get("walls") or {}
    measure = ctx.get("measure") or {}
    return dict(state, form=form), dict(
        ctx, plan={k: measure[k] for k in ("fronts", "spots")} if form.get("planned") and measure.get("spots") else None,
        colours=ctx["exact"], spans=[b["at"] for b in ctx["blocks"]], stand=[b["at"] for b in ctx["blocks"]],
        walls={f"p{k}": [dict(w, lab=(ctx["exact"]["parts"].get(k) or {}).get("wall")) for w in walls[f"p{p['from']}"]]
               for k, p in enumerate(form["parts"]) if walls.get(f"p{p['from']}")}, counted=grid.masses(form))


def has_garages(form: dict) -> bool:
    """Whether a reading says the building has garage doors (or big doors), anywhere."""
    def n(v):
        try:
            return int(v or 0)
        except (TypeError, ValueError):
            return 0
    g = form.get("garage") if isinstance(form.get("garage"), dict) else {}
    parts = [p for p in form.get("parts") or [] if isinstance(p, dict)]
    return n(g.get("doors")) + n(form.get("big_doors")) + sum(
        n((p.get("front") or {}).get("garage_doors") if isinstance(p.get("front"), dict) else 0) +
        n(p.get("side_garage_doors")) for p in parts) > 0


def absent(check: dict, form: dict, numbers: dict, blocks: list | None) -> list:
    """The numbers of the form's parts the photo's building does not have: the check says so (`vision.check`,
    asked twice), and fewer blocks are outlined on the photo than the form has parts; each alone is wrong too
    often. The smallest parts first, no more of them than there are too many, and never the main one. They are
    left out where the build matches the photo no worse without them (`refine_one`)."""
    parts = [p for p in form.get("parts") or [] if isinstance(p, dict)]
    many = len(parts) - len(blocks or [])
    if not blocks or many <= 0 or form.get("units"):
        return []
    from .compose import _main_index
    said = {numbers.get(a.get("part")) for a in check.get("parts") or [] if isinstance(a, dict) and a.get("exists") is False}
    said = [i for i in said if i is not None and i < len(parts) and i != _main_index(parts)]
    return sorted(sorted(said, key=lambda i: float(parts[i].get("share") or 0))[:many])


SIZED = ("storeys", "height", "depth", "footprint", "share", "part_height", "part_depth", "part_level", "part_forward", "mirror")


def resizes(edit: dict, state: dict) -> bool:
    """Whether a correction would change what a grand front's outlines settle: how large its parts are and where they stand."""
    return bool(state["form"].get("drawn")) and edit["op"] in SIZED


def check_round(cur: dict, ctx: dict, vlm, photo, log=print, mode: str = "agree", asked: tuple | None = None) -> tuple:
    """(build, log entry): the photo-only check (`vision.check`: each of the build's parts as
    the photo shows it, asked of the photo alone) against the build, and each correction its
    answers ask for (`edits.from_check`) kept in turn unless the measures find it CHECK_GAIN
    worse; a mirror image last (it renumbers the parts). `mode` "agree" (the default) acts only on
    the answers the form's reading agrees with (`edits.agreed_with_form`): on the 50 test photos,
    acting on all of them fixed 7 part-level answers and broke 7 (146 of 185 either way), since
    the model's two readings, where they disagree, are right about as often as wrong; "full" acts
    on all (for a stronger model, or a person's answers: with right answers the check took round
    3's builds from 144 to 155). `asked`: (descriptions, numbers, answers) when they were asked already."""
    from . import edits as E
    from .spec import BlueprintError
    from .facade import levels
    descs, numbers, chk = asked or ask_check(cur, vlm, photo)
    door_levels = levels(cur["bp"], ctx["openings3d"]) if ctx.get("openings3d") else {}
    use = chk if mode == "full" else E.agreed_with_form(chk, cur["state"]["form"], numbers)
    cands = E.from_check(use, cur["state"], cur["bp"], numbers, door_levels)
    # per-part corrections first, then removing parts (the highest first: the others keep their
    # numbers), a mirror image last; after either, the part numbers the rest name have changed
    cands.sort(key=lambda e: (e["op"] == "mirror", e["op"] == "remove_part",
                              -int(e.get("part", 0)) if e["op"] == "remove_part" else 0))
    entry = {"round": "check", "mode": mode, "check": {k: v for k, v in chk.items() if k not in ("text", "text2")},
             "parts": descs,
             "door_levels": door_levels, "measured": _scores(cur), "judged": []}
    todo = [e for e in cands if not resizes(e, cur["state"])]
    for _ in range(3):                                 # again after a change: a split level needs its storey first
        left, changed = [], False
        for e in todo:
            new, note = E.apply(cur["state"], e, cur["bp"])
            if note or new == cur["state"]:
                entry["judged"].append({"edit": E.label(e), "verdict": note or "already so"})
                continue
            try:
                res = evaluate(new, ctx)
            except (BlueprintError, ValueError, KeyError, TypeError, IndexError) as ex:
                entry["judged"].append({"edit": E.label(e), "verdict": f"invalid: {type(ex).__name__}: {ex}"[:200]})
                continue
            gain = (res["measured"] - cur["measured"]) if res["measured"] is not None and cur["measured"] is not None                 else 0.0
            need = DOORS_GAIN if e.get("doors_agree") else STRICT_GAIN if e["op"] in ("remove_part", "mirror") \
                else CHECK_GAIN
            if res["key"] != cur["key"] and gain >= need:
                entry["judged"].append({"edit": E.label(e), "verdict": "kept", "gain": round(gain, 3)})
                res["edit"] = e
                cur, changed = res, True
                log(f"  check: kept {E.label(e)} (measured gain {gain:+.3f})")
                if e["op"] in ("remove_part", "mirror"):  # the parts are renumbered: no retries by number
                    left = [(x, g) for x, g in left if x["op"] in ("remove_part", "mirror")]
            elif res["key"] == cur["key"]:
                entry["judged"].append({"edit": E.label(e), "verdict": "no change"})
            else:
                left.append((e, gain))
        todo = [e for e, _ in left]
        if not changed or not todo:
            break
    entry["judged"] += [{"edit": E.label(e), "verdict": "measured worse", "gain": round(g, 3)} for e, g in left]
    entry["accepted"] = [j["edit"] for j in entry["judged"] if j["verdict"] == "kept"]
    return cur, entry


OPENINGS = ("windows", "doors", "garages")
STRETCH = 0.05           # what outlined blocks lose for a changed width to height, per e-fold


def stretched(scale: dict | None) -> float:
    """What outlined blocks lose for the fit's `scale`: drawn on the photo, they have its width to height, and
    blocks that only fit with another were outlined wrongly."""
    scale = scale or {}
    return STRETCH * abs(float(np.log(scale.get("width", 1.0) / scale.get("height", 1.0))))


def shape_score(res: dict) -> float:
    """A build's score with its windows and doors at half their weight: they are placed on whatever walls it
    has, so they say less about its shape."""
    from .score import WEIGHTS
    s = {k: v[0] for k, v in res["scores"].items() if k in WEIGHTS}
    w = {k: WEIGHTS[k] * (0.5 if k in OPENINGS else 1.0) for k in s}
    return sum(w[k] * v for k, v in s.items()) / max(1e-9, sum(w.values()))


def own_gain(edit: dict, before: dict, after: dict) -> float:
    """How much a correction gains on the measures it should move (`AFFECTS`; the shape's for the
    rest), weighted as the total weighs them."""
    from .score import WEIGHTS
    keys = [k for k in AFFECTS.get(edit["op"], SHAPE) if k in before["scores"] and k in after["scores"]]
    if not keys:
        return 0.0
    w = sum(WEIGHTS[k] for k in keys)
    return sum(WEIGHTS[k] * (after["scores"][k][0] - before["scores"][k][0]) for k in keys) / w


# the outlines tried without, together, and how much better the build must be without them
DRAWN = {"gables": ("gable",), "porches": ("porch_roof", "post", "railing"), "walls": ("wall",),
         "details": ("shutter", "bay", "dormer", "chimney")}
POOR = {"gables": 0.02, "porches": 0.035, "walls": 0.035, "details": 0.02}    # (the score hardly sees a porch)
DRAWN_FRONT = 0.1        # how much more a grand front's outlined proportions count than what the score says of them
STANDING = 0.08          # the same for the porches and balconies outlined on their own (`porches`)

# the heights and depths the fit tries, times the reading's
FIT_STEPS = (0.62, 0.72, 0.85, 0.93, 1.08, 1.18, 1.38, 1.6)


def fit_shape(cur: dict, ctx: dict, log=print) -> tuple:
    """(build, what was fitted): the photo's camera and the building's height, depth and width
    against each other, fitted together to the photo's outline: the camera first, then each
    scale that makes the outline fit clearly better, then the camera again (a height or a width with its own
    camera: a tall building near by and a lower one farther off look alike). A photo's outline
    alone cannot tell a tall building from a near camera, so both stay near what was measured
    (`camera.LEEWAY`; a scale costs more the farther it goes)."""
    from . import camera
    from .spec import BlueprintError
    pf = ctx["photo_facts"]
    if pf is None:
        return cur, {}
    start = ctx["camera"]
    ctx["camera"], like = camera.fit(cur["build"]["shape"] > 0, pf, start)
    rec = {"camera_measured": start, "outline": [round(like, 3)], "scale": {}}

    def try_scale(axis: str, f: float):
        state = json.loads(json.dumps(cur["state"]))
        sc = state["adjust"].setdefault("scale", {})
        sc[axis] = round(float(sc.get(axis, 1.0)) * f, 3)
        if not 0.4 <= sc[axis] <= 2.5:
            return None
        try:
            b = build_of(state, ctx)
        except (BlueprintError, ValueError, KeyError, TypeError, IndexError):
            return None
        occ = b["shape"] > 0
        cam = camera.fit(occ, pf, start, 1)[0] if axis != "depth" else ctx["camera"]
        sil = camera.outline(camera.surface_points(occ), camera.frame(occ), cam)
        return camera.likeness(sil, pf) - 0.015 * (np.log(sc[axis]) / 0.3) ** 2, state
    for _ in range(2):
        changed = False
        # (its sizes were measured in 3D, or a grand front's were drawn on the photo, which looks straight at it)
        for axis in () if cur["state"]["form"].get("planned") or cur["state"]["form"].get("drawn") or ctx.get("rough") else ("height", "depth", "width"):
            base = try_scale(axis, 1.0)
            tried = [t for t in (try_scale(axis, f) for f in FIT_STEPS) if t is not None]
            if base is None or not tried:
                continue
            best = max(tried, key=lambda t: t[0])
            if best[0] > base[0] + 0.012:
                cur, changed = dict(cur, state=best[1]), True
        if not changed:
            break
        ctx["camera"], like = camera.fit(build_of(cur["state"], ctx)["shape"] > 0, pf, start)
        rec["outline"].append(round(like, 3))
    cur = evaluate(cur["state"], ctx)
    rec.update(camera=ctx["camera"], scale=cur["state"]["adjust"].get("scale") or {})
    log(f"  fitted: outline {rec['outline']}, scale {rec['scale']}")
    return cur, rec


def with_ground(cur: dict, ctx: dict) -> dict:
    """A finished build with the ground the drawing shows round it (`front.ground`)."""
    from .build import build
    from .camera import picture
    from .front import ground
    bp = ground(cur["bp"], ctx["items"], ctx["camera"])
    if not (bp.get("site") or {}).get("ground"):
        return cur
    b = build(bp)
    pic = picture(b, ctx["camera"], ctx["size"], about=cur["build"])
    return dict(cur, bp=dict(bp, meta=cur["bp"].get("meta")), build=b, rgba=pic["rgba"] if pic else cur["rgba"])


def with_gables(cur: dict, ctx: dict, log=print) -> dict:
    """The build with the drawing's front gables it lacks (`front.add_gables`), when its shape fits
    the photo about as well with them (the eaves of a build are rarely exact enough for better)."""
    if not any(i["kind"] == "gable" for i in ctx.get("items") or []) or not cur["scores"]:
        return cur
    ctx["gables"] = True
    res = evaluate(cur["state"], ctx)
    if len(res["bp"]["masses"]) > len(cur["bp"]["masses"]) and own_gain({"op": "gables"}, cur, res) >= -0.03:
        log(f"  gables drawn: {len(res['bp']['masses']) - len(cur['bp']['masses'])} added")
        return res
    ctx["gables"] = False
    return cur


def without_poor(cur: dict, ctx: dict, log=print) -> dict:
    """The build without the kinds of outlines it fits the photo clearly better without
    (`DRAWN`): traced badly, or through a camera that is off, they do harm."""
    if not ctx.get("items") or not cur["scores"]:
        return cur
    for name, kinds in DRAWN.items():
        items = ctx["items"]
        ctx["items"] = [i for i in items if i["kind"] not in kinds]
        if len(ctx["items"]) < len(items):
            res = evaluate(cur["state"], ctx)
            gain = shape_score(res) - shape_score(cur) if res["scores"] else 0.0
            if gain > POOR[name]:
                log(f"  outlined {name} left out: {gain:+.3f} without them")
                ctx.setdefault("left_out", []).append(name)
                cur = res
                continue
        ctx["items"] = items
    if ctx.get("porches"):
        got, ctx["porches"] = ctx["porches"], None
        res = evaluate(cur["state"], ctx)
        if res["scores"] and res["measured"] > cur["measured"] + STANDING:
            log(f"  outlined porches and balconies left out: {res['measured'] - cur['measured']:+.3f} without them")
            ctx.setdefault("left_out", []).append("standing")
            return res
        ctx["porches"] = got
    return cur


def build_of(state: dict, ctx: dict) -> dict:
    """Only the blocks of a state, without drawing or scoring them."""
    from .build import build
    from .compose import compose
    bp = compose(state["form"], state["style"], state["kind"], ctx["measure"], adjust=state["adjust"],
                 colours=ctx.get("colours"))
    if ctx.get("boxes") or ctx.get("openings3d"):
        bp, _ = placed(bp, ctx)
    return build(bp)


def ask_check(cur: dict, vlm, photo) -> tuple:
    """(descriptions of a build's parts, their numbers in the form, the photo-only check's answers about them)."""
    from . import edits as E
    from . import vision
    descs, numbers = E.check_parts(cur["bp"], cur["state"])
    return descs, numbers, vision.check(vlm, photo, descs)


def start_build(stem: str, out: Path, log=print, gone=()) -> tuple:
    """(build, what was fitted, ctx, photo, state, "read" or "outlined"): a photo's reading (without its parts
    `gone`) built with its parts as read and as outlined on the photo, the one that matches the photo better."""
    from . import edits as E
    from .spec import BlueprintError
    ctx, photo, read = context(stem, out, gone)
    start = E.initial(read)
    outlined = [as_outlined(E.initial(read), ctx)]
    if outlined[0][0] is None:
        outlined = []
    elif outlined[0][0]["form"].get("planned"):        # and as it is without the measured walls: a measurement can be off
        outlined.append(as_outlined(E.initial(read), ctx, False))

    def fitted_build(state, ctx):
        if state["form"].get("planned") and ctx["photo_facts"] is not None:      # seen from where it was measured
            from . import camera
            ctx["camera"] = camera.from_fronts(ctx["camera"], ctx["measure"]["fronts"], build_of(state, ctx)["shape"] > 0)
        cur, fitted = fit_shape(evaluate(state, ctx), ctx, log)
        return without_poor(with_gables(cur, ctx, log), ctx, log), fitted
    ctx["rough"] = any(s["form"].get("drawn") for s, _ in outlined)      # (only looked at next to the outlined one: not fitted as closely)
    cur, fitted = fitted_build(start, ctx)
    shape = "read"
    parts = len(start["form"].get("parts") or [])
    best = cur["measured"]
    for start2, ctx2 in outlined:                      # its parts as read, or as outlined: what fits the photo
        try:
            cur2, fitted2 = fitted_build(start2, ctx2)
        except (BlueprintError, ValueError, KeyError, TypeError, IndexError) as ex:
            log(f"  the outlined blocks cannot be built: {ex}")
        else:
            b = cur2["measured"] - stretched(fitted2.get("scale"))
            log(f"  {'as read' if shape == 'read' else 'the best so far'} {best:.3f}, as outlined"
                f"{' and measured' if start2['form'].get('planned') else ''} {b:.3f}")
            more = shape == "read" and len(start2["form"]["parts"]) > parts
            b += DRAWN_FRONT if start2["form"].get("drawn") else 0.0
            if b >= best + (0.01 if more else 0.0):    # (more parts fit any outline better)
                cur, fitted, ctx, start, shape, best = cur2, fitted2, ctx2, start2, "outlined", b
    return cur, fitted, ctx, photo, start, shape


def refine_one(stem: str, out: Path, vlm, rounds: int = 8, log=print, check: str = "agree", site: bool = True) -> dict:
    """The first build of a photo's reading, corrected (see the module docstring), with the ground
    the photo shows round it (`site`); saved as
    <stem>/first.* and final.*, and the log as <stem>.refine.json."""
    from . import edits as E
    from .spec import BlueprintError
    t0 = time.time()
    cur, fitted, ctx, photo, start, shape = start_build(stem, out, log)
    asked, gone = None, []
    if vlm is not None and check != "off":
        asked = ask_check(cur, vlm, photo)
        gone = absent(asked[2], start["form"], asked[1], ctx.get("blocks"))
    if gone:                                           # built again from the start without them
        less = start_build(stem, out, log, gone)
        gain = less[0]["measured"] - cur["measured"] if less[0]["measured"] is not None and cur["measured"] is not None else 0.0
        log(f"  parts the photo does not have: {[g + 1 for g in gone]}, measured {gain:+.3f} without them")
        if gain >= 0.0:
            (cur, fitted, ctx, photo, start, shape), asked = less, None
        else:
            gone = []
    first = evaluate(start, ctx)                       # through the same camera, to compare
    hist, no_effect, limits, invalid, kept = [], [], [], [], []
    if vlm is not None and check != "off":
        cur, entry = check_round(cur, ctx, vlm, photo, log, check, asked)
        hist.append(entry)
        kept += entry["accepted"]
    tried = set()
    for rnd in range(rounds):
        entry = {"round": rnd, "measured": _scores(cur), "conflicts": cur.get("conflicts") or [], "judged": []}
        hist.append(entry)
        cands = E.from_conflicts(cur.get("conflicts"), cur["state"], cur["bp"])
        cands += E.from_measures(cur["diag"], cur["state"], cur["bp"]) if cur["diag"] else []
        cands = [e for e in cands if not resizes(e, cur["state"])]
        better = []
        for e in cands:
            name = E.label(e)
            if (cur["key"], name) in tried:
                continue
            tried.add((cur["key"], name))
            new, note = E.apply(cur["state"], e, cur["bp"])
            if note:
                (invalid if note.startswith("invalid") else limits).append({"round": rnd, "edit": name, "note": note})
                continue
            if new == cur["state"]:
                continue
            try:
                res = evaluate(new, ctx)
            except (BlueprintError, ValueError, KeyError, TypeError, IndexError) as ex:
                invalid.append({"round": rnd, "edit": name, "note": f"{type(ex).__name__}: {ex}"[:200]})
                continue
            if res["key"] == cur["key"]:
                no_effect.append({"round": rnd, "edit": name, "why": e.get("why")})
                continue
            if not res["scores"] or not cur["scores"]:
                continue
            own, total = own_gain(e, cur, res), res["measured"] - cur["measured"]
            # what the form asked and the build could not do is kept unless the measures object
            ok = total >= CHECK_GAIN / 2 if e.get("why") == "conflict" else own >= OWN_GAIN and total >= TOTAL_LOSS
            entry["judged"].append({"edit": name, "why": e.get("why"), "own": round(own, 3), "total": round(total, 3),
                                    "verdict": "helps" if ok else "too small a gain" if total >= TOTAL_LOSS else "worse"})
            if ok:
                better.append((e.get("why") == "conflict", own, name, res))
        if not better:
            entry["stop"] = "no correction helped"
            break
        _, own, name, cur = max(better, key=lambda t: t[:2])
        entry["accepted"] = name
        kept.append(name)
        log(f"  kept {name} (gained {own:+.3f} on its own measures)")
    d = out / stem
    d.mkdir(parents=True, exist_ok=True)
    from .minecraft.schem import write_schem
    if site and ctx.get("items") and cur["rgba"] is not None:       # after the last score: the ground is not the building
        cur = with_ground(cur, ctx)
    for tag, res in (("first", first), ("final", cur)):
        if res["rgba"] is not None:
            view(res).save(d / f"{tag}.png")
        (d / f"{tag}.blueprint.json").write_text(json.dumps(res["bp"], indent=1), encoding="utf-8")
        try:
            write_schem(res["build"]["shape"], res["build"]["material"], d / f"{tag}.schem")
        except ImportError:                            # no nbtlib here (r2m_vlm): `python -m blueprint` writes it
            pass
    rec = {"id": stem, "camera": ctx["camera"], "fit": fitted, "shape": shape, "measured": ctx["measure"] is not None,
           "photo_measures": ctx["photo_facts"] is not None,
           "first": {"measured": _scores(first)}, "final": {"measured": _scores(cur), "state": cur["state"]},
           "outlines_left_out": ctx.get("left_out") or [], "parts_left_out": gone, "kept": kept, "rounds": hist, "conflicts": {"first": first.get("conflicts") or [],
                                                       "final": cur.get("conflicts") or []},
           "limits": limits, "no_effect": no_effect, "invalid": invalid, "seconds": round(time.time() - t0, 1)}
    (out / f"{stem}.refine.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    return rec


# --- judge: the first build against the final one, both orders -----------------------------

def judge(stem: str, out: Path, vlm) -> dict:
    """The vision model's verdict, first build against final, asked twice with the order
    swapped: "final" or "first" only when both answers agree (with Qwen3.5-9B mostly "tie": it
    picks the image shown last; kept to test other models)."""
    from PIL import Image

    from .describe import ask, parse_json
    from .vision import COMPARE, _small
    d = out / stem
    rec = _json(out / f"{stem}.refine.json") or {}
    if not rec.get("kept"):                            # the loop changed nothing: nothing to judge
        rec = {"id": stem, "votes": [], "verdict": "unchanged"}
        (out / f"{stem}.judge.json").write_text(json.dumps(rec), encoding="utf-8")
        return rec
    photo = Image.open(out / "_work" / stem / "photo.png").convert("RGB")
    a, b = Image.open(d / "first.png"), Image.open(d / "final.png")
    votes = []
    for first_shown in ("first", "final"):
        ims = [a, b] if first_shown == "first" else [b, a]
        js = parse_json(ask(*vlm, [_small(photo), _small(ims[0]), _small(ims[1])], COMPARE, 60)) or {}
        pick = js.get("closer")
        votes.append(None if pick not in (2, 3) else (first_shown if pick == 2 else
                                                      ("final" if first_shown == "first" else "first")))
    verdict = votes[0] if votes[0] == votes[1] else "tie"
    rec = {"id": stem, "votes": votes, "verdict": verdict}
    (out / f"{stem}.judge.json").write_text(json.dumps(rec), encoding="utf-8")
    return rec


def summary(out: Path) -> dict:
    """Over a run: first and final scores, and the corrections kept."""
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("*.refine.json"))]
    judged = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("*.judge.json"))]

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return round(float(np.mean(vals)), 3) if vals else None
    s = {"photos": len(recs)}
    for tag in ("first", "final"):
        s[tag] = {"measured": mean(r[tag]["measured"].get("total") for r in recs),
                  "outline": mean(r[tag]["measured"].get("outline") for r in recs),
                  "proportions": mean(r[tag]["measured"].get("proportions") for r in recs)}
    s["changed"] = sum(1 for r in recs if r["kept"])
    s["kept"] = Counter(k.split("(")[0] for r in recs for k in r["kept"]).most_common()
    s["no_effect"] = Counter(n["edit"] for r in recs for n in r["no_effect"]).most_common(25)
    s["limits"] = Counter(n["note"] for r in recs for n in r["limits"]).most_common(10)
    s["judge"] = dict(Counter(j["verdict"] for j in judged))
    s["seconds"] = mean(r["seconds"] for r in recs)
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("prepare", "roofs", "looks", "draw", "settle", "grand", "run", "judge", "summary"))
    ap.add_argument("photos", nargs="*", type=Path, help="photos, or folders of <id>/photo.jpg")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--redo", action="store_true", help="run photos that already have a result again")
    ap.add_argument("--model", default=None, help="the vision model (describe.load_model; default its MODEL)")
    ap.add_argument("--roof-view", default=ROOF_VIEW, choices=("full", "crop", "box"),
                    help="what the roof pass shows of each part (vision.part_view)")
    ap.add_argument("--no-site", action="store_true", help="the building alone, without the ground round it")
    ap.add_argument("--check", default="agree", choices=("agree", "full", "off"),
                    help="the photo-only check: act on the answers the form agrees with, on all, or skip it")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "summary":
        print(json.dumps(summary(out), indent=1))
        return 0
    photos = photos_of(args.photos)
    suffix = {"prepare": "photo", "run": "refine", "judge": "judge", "roofs": "read", "looks": "read", "draw": "drawing", "settle": "settled", "grand": "grand"}[args.stage]
    if args.stage in ("roofs", "looks"):               # readings that have no such pass yet
        todo = [p for p in photos if (out / f"{stem_of(p)}.read.json").is_file() and (
            args.redo or args.stage not in (_json(out / f"{stem_of(p)}.read.json") or {}))]
    else:
        todo = [p for p in photos if args.redo or not (out / f"{stem_of(p)}.{suffix}.json").is_file()]
    if not todo:
        return 0
    from .describe import MODEL, SERVER_MODELS, load_model
    args.model = args.model or MODEL
    t = time.time()
    vlm = load_model(args.model)
    seg = None
    if args.stage == "prepare":
        from . import segment
        seg = segment.load("cpu" if args.model in SERVER_MODELS else "cuda")
    print(f"models loaded in {time.time() - t:.0f} s", flush=True)
    for p in todo:
        stem = stem_of(p)
        t = time.time()
        try:
            if args.stage == "roofs":
                from PIL import Image

                from .describe import photo as load_photo
                mf = out / "_work" / stem / "mask.png"
                mask = np.array(Image.open(mf)) > 127 if mf.is_file() else None
                r = add_roofs(_json(out / f"{stem}.read.json"), vlm, load_photo(p), out / f"{stem}.read.json", mask,
                              args.roof_view)
                print(f"{stem}: {r['seconds_roofs']} s, {r['roofs']}", flush=True)
            elif args.stage == "looks":
                from .describe import photo as load_photo
                r = add_looks(_json(out / f"{stem}.read.json"), vlm, load_photo(p), out / f"{stem}.read.json")
                print(f"{stem}: {r['seconds_looks']} s", flush=True)
            elif args.stage == "draw":
                r = add_drawing(stem, out, vlm)
                r["seconds"] += add_outlines(stem, out, vlm)["seconds"]
                print(f"{stem}: {r['seconds']} s, {dict(Counter(i['kind'] for i in r['items']))}", flush=True)
            elif args.stage == "settle":
                r = add_settled(stem, out, vlm)
                print(f"{stem}: {r['seconds']} s, side {r['side'] and r['side']['is']}, roofs {[w['is'] for w in r['ways']]}, "
                      f"porches {[a['is'] for a in r['porches']]}", flush=True)
            elif args.stage == "grand":
                print(f"{stem}: {add_grand(stem, out, vlm)}", flush=True)
            elif args.stage == "prepare":
                f = prepare(p, out, vlm, seg, args.roof_view)
                print(f"{stem}: {time.time() - t:.0f} s, building {f['share']:.0%} of the photo, side {f['locate']['side']}, "
                      f"{len(f['openings'])} openings", flush=True)
            elif args.stage == "run":
                print(f"{stem}:", flush=True)
                r = refine_one(stem, out, vlm, args.rounds, check=args.check, site=not args.no_site)
                print(f"{stem}: {r['first']['measured'].get('total')} -> {r['final']['measured'].get('total')} in {r['seconds']} s, "
                      f"kept {r['kept']}", flush=True)
            else:
                r = judge(stem, out, vlm)
                print(f"{stem}: {r['verdict']} {r['votes']}", flush=True)
        except Exception as ex:  # noqa: BLE001  one photo's failure must not stop the run
            import traceback
            print(f"{stem}: FAILED {type(ex).__name__}: {ex}", flush=True)
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    sys.exit(main())
