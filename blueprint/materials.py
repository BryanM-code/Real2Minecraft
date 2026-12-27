"""Colour and material words, and the photo's own colours -> blocks.

The vision model reports colours and materials in words ("cream wood siding", "dark grey
roof"), and the photo's pixels give the colour itself (`segment.part_colours`), darkened or
tinted by the light. `match` weighs both: the word says what colour the thing is, the pixels
which shade of it, and the nearest of the blocks that suit the material is taken.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

BASES = {"brick": "bricks", "stone": "stone_bricks", "concrete": "smooth_stone"}

# the blocks that can stand for each wall material, the usual ones first (a small preference)
_PAINTED = ("smooth_quartz", "white_concrete", "smooth_sandstone", "white_terracotta", "light_gray_concrete",
            "smooth_stone", "gray_concrete", "light_gray_terracotta", "terracotta", "packed_mud", "yellow_terracotta",
            "orange_terracotta", "red_terracotta", "pink_terracotta", "brown_terracotta", "green_terracotta",
            "light_blue_terracotta", "cyan_terracotta", "blue_terracotta", "purple_terracotta", "mushroom_stem",
            "polished_blackstone", "red_concrete", "blue_concrete", "light_blue_concrete", "cyan_concrete",
            "yellow_concrete", "green_concrete", "purple_concrete", "black_concrete", "bone_block")
WALLS = {
    "wood_siding": ("smooth_quartz", "birch_planks", "spruce_planks", "dark_oak_planks", "oak_planks", "pale_oak_planks",
                    "mangrove_planks", "cherry_planks", "acacia_planks", "jungle_planks", "warped_planks",
                    "polished_andesite", "smooth_sandstone", "light_gray_concrete", "gray_concrete", "red_terracotta",
                    "yellow_terracotta", "green_terracotta", "light_blue_terracotta", "cyan_terracotta",
                    "brown_terracotta", "white_terracotta", "blue_terracotta", "stripped_spruce_log", "blackstone",
                    "yellow_concrete", "light_blue_concrete", "red_concrete", "mushroom_stem", "bone_block", "smooth_stone",
                    "polished_diorite", "white_concrete"),
    "brick": ("bricks", "stone_bricks", "mud_bricks", "deepslate_bricks", "tuff_bricks",
              "smooth_sandstone", "cut_sandstone", "quartz_bricks", "terracotta", "brown_terracotta",
              "light_gray_terracotta", "white_terracotta", "red_terracotta", "polished_blackstone_bricks", "bone_block"),
    "stone": ("stone_bricks", "smooth_sandstone", "andesite", "cobblestone", "tuff_bricks", "smooth_stone",
              "polished_diorite", "cut_sandstone", "calcite", "granite", "polished_granite", "mud_bricks",
              "deepslate_bricks", "smooth_red_sandstone", "polished_blackstone_bricks",
              "smooth_quartz", "packed_mud", "mushroom_stem", "bone_block"),
    "stucco": _PAINTED,
    "concrete": ("light_gray_concrete", "smooth_stone", *_PAINTED),
    "metal": ("light_gray_concrete", "iron_block", "polished_andesite", *_PAINTED),
    "glass": ("light_blue_stained_glass", "gray_stained_glass", "light_gray_stained_glass", "cyan_stained_glass",
              "blue_stained_glass", "glass", "black_stained_glass"),
    "logs": ("spruce_log", "stripped_spruce_log", "dark_oak_log", "oak_log", "stripped_oak_log", "stripped_birch_log",
             "acacia_log"),
    "timber_frame": ("white_terracotta", "smooth_quartz", "smooth_sandstone", "bricks", "mud_bricks",
                     "yellow_terracotta", "terracotta"),
}
# roofs need stairs and slabs
ROOFS = ("stone_bricks", "deepslate_tiles", "polished_andesite", "dark_oak_planks", "bricks", "spruce_planks",
         "mangrove_planks", "granite", "polished_granite", "cut_copper", "exposed_cut_copper", "oxidized_cut_copper",
         "weathered_cut_copper", "cobbled_deepslate", "polished_blackstone", "blackstone", "mud_bricks", "dark_prismarine",
         "smooth_sandstone", "smooth_quartz", "polished_diorite", "oak_planks", "acacia_planks", "red_nether_bricks",
         "tuff_bricks", "red_sandstone")
DOMES = ROOFS + ("gold_block", "white_concrete", "light_blue_terracotta", "smooth_stone")
TRIMS = ("quartz_block", "dark_oak_planks", "spruce_planks", "stone_bricks", "polished_blackstone", "smooth_sandstone",
         "polished_andesite", "dark_prismarine", "mangrove_planks", "red_nether_bricks", "warped_planks", "birch_planks",
         "oak_planks", "bricks", "polished_diorite", "yellow_terracotta", "deepslate_tiles", "cherry_planks",
         "oxidized_cut_copper", "blue_concrete", "green_terracotta", "red_terracotta", "light_blue_concrete")
DOORS = ("spruce_planks", "birch_planks", "dark_oak_planks", "mangrove_planks", "oak_planks", "warped_planks",
         "crimson_planks", "acacia_planks", "jungle_planks", "pale_oak_planks", "cherry_planks")

# shutter colours no wood comes in: painted on the wall beside the window (`build._window`)
PAINTED_SHUTTERS = ("gray_concrete", "cyan_terracotta", "polished_andesite", "light_blue_terracotta", "blue_terracotta", "smooth_quartz")
SHUTTERS = DOORS + PAINTED_SHUTTERS

# colour words at their usual L*a*b*; a phrase is the mean of the words it has
WORDS = {"white": (92, 0, 3), "whitewashed": (92, 0, 3), "ivory": (90, 0, 9), "cream": (87, 1, 16), "beige": (80, 2, 17),
         "tan": (72, 4, 24), "sand": (80, 2, 22), "sandstone": (78, 3, 22), "buff": (76, 5, 24), "khaki": (70, 1, 24),
         "yellow": (82, 4, 34), "ochre": (62, 15, 45), "gold": (76, 6, 55), "golden": (76, 6, 50), "orange": (60, 32, 48),
         "terracotta": (50, 24, 27), "adobe": (55, 17, 25), "salmon": (68, 26, 20), "peach": (80, 13, 20),
         "pink": (76, 17, 9), "red": (40, 38, 24), "maroon": (28, 28, 14), "burgundy": (26, 28, 10),
         "brick": (46, 21, 18), "rust": (43, 28, 32), "copper": (55, 26, 31), "brown": (38, 11, 24),
         "chocolate": (28, 12, 16), "wood": (45, 13, 28), "grey": (58, 0, 0), "gray": (58, 0, 0), "silver": (75, 0, 0),
         "slate": (38, 0, -3), "charcoal": (26, 0, -1), "black": (14, 0, 0), "green": (45, -18, 16),
         "olive": (42, -5, 28), "teal": (42, -22, -6), "turquoise": (60, -28, -6), "blue": (48, -3, -32),
         "navy": (22, 4, -22), "purple": (38, 25, -22), "verdigris": (60, -28, 8), "mint": (82, -16, 6), "lilac": (70, 14, -14), "clear": (84, -6, -7)}


@lru_cache(maxsize=512)
def word_lab(word: str) -> tuple | None:
    """A colour phrase ("dark reddish brown") as L*a*b*, or None when it names no colour."""
    w = str(word or "").lower().replace("_", " ").replace("-", " ")
    found = [WORDS[k] for k in WORDS if re.search(rf"\b{k}", w)]
    if "red brick" in w or w.strip() in ("brick red",):
        found = [WORDS["brick"]]
    if not found:
        return (30, 0, 0) if "dark" in w else (80, 0, 2) if "light" in w or "pale" in w else None
    L, a, b = np.mean(found, axis=0)
    if "dark" in w:
        L = L * 0.62
    elif "light" in w or "pale" in w or "off white" in w:
        L = L + (90 - L) * 0.5
    return float(L), float(a), float(b)


@lru_cache(maxsize=1024)
def block_lab(block: str) -> tuple:
    from .minecraft.colours import game_colour
    from .segment import lab_colours
    return tuple(float(v) for v in lab_colours(np.array(game_colour(block)[:3], float)))


def colour_target(word, seen, exact: bool = False) -> tuple | None:
    """The colour to build: the word's, moved a little towards the photo's pixels (`seen`,
    L*a*b*). The light changes lightness most and washes colour out, so lightness moves little,
    a word's colour is never bleached by grey pixels, and a grey or white stays one under a
    blue sky. Without a word, the pixels. `exact`: the pixels are this surface's alone (outlined): shade
    only darkens, so one brighter than its word is brighter."""
    w = word_lab(str(word or ""))
    if seen is None:
        return w
    s = np.asarray(seen, float)
    if w is None:
        return tuple(s)
    w = np.asarray(w, float)
    cw, cs = float(np.hypot(*w[1:])), float(np.hypot(*s[1:]))
    far = float(np.linalg.norm((s - w)[1:]))
    share = 0.5 if far < 20 else 10.0 / far
    if cs < 0.6 * cw or (cw < 6 and cs < 15):
        share = 0.0
    if exact and s[0] > w[0]:
        dL = brighter(s[0] - w[0], cw < 14 and cs < 15)
    else:
        dL = float(np.clip(0.2 * (s[0] - w[0]), -7, 7))
    return float(w[0] + dL), *(float(v) for v in w[1:] + (s - w)[1:] * share)


def brighter(by: float, grey: bool) -> float:
    """How much lighter than its name to take a surface whose own pixels are `by` lighter: "grey" says
    little about how light a grey is, "brown" and "red" more."""
    return min(0.8 * by, 30.0) if grey else min(0.5 * by, 22.0)


def match(blocks, word=None, seen=None, default: str | None = None, exact: bool = False) -> str:
    """The one of `blocks` nearest the colour a word and the photo's pixels give; without
    either, `default` (else the first). Hue counts more than lightness: a wall in shade keeps its colour."""
    target = colour_target(word, seen, exact)
    if target is None:
        return default or blocks[0]
    named = word_lab(str(word or ""))
    return nearest(blocks, target, named is not None and float(np.hypot(*named[1:])) > 20)


EARTH = ("brown", "tan", "beige", "cream", "sand")


def wall_target(words, seen, white: float | None = None) -> tuple | None:
    """The colour of a wall outlined on the photo: the mean of what its readings call it, moved
    towards its own pixels (`seen`, L*a*b*) more than `match` does, since they are that wall's
    alone. `white`: how light something white is in the same photo, to take the light out."""
    labs = [lab for lab in (word_lab(str(w or "")) for w in words) if lab]
    if not labs:
        return None if seen is None else tuple(seen)
    mean = np.mean(labs, 0)
    if max(float(np.linalg.norm(np.asarray(lab) - labs[0])) for lab in labs) > 45:
        mean = np.asarray(labs[0], float)              # they name different colours: the first
    if seen is None:
        return tuple(float(v) for v in mean)
    s = np.asarray(seen, float).copy()
    if white:
        s[0] = min(95.0, s[0] * float(np.clip(92.0 / max(white, 1.0), 0.9, 1.3)))
    cm, cs = float(np.hypot(*mean[1:])), float(np.hypot(*s[1:]))
    # shade and haze take colour out: a named colour keeps most of its own, a pale one follows the pixels
    # (an earth colour's name says more colour than such a wall has)
    earth = any(e in str(w) for w in words for e in EARTH)
    share = 0.15 if cs < 0.6 * cm and cm > 14 and not earth else 0.0 if cm < 6 and cs < 15 else 0.5
    L = mean[0] + (brighter(s[0] - mean[0], True) if s[0] > mean[0] and (cm < 14 or earth) and cs < 15 else
                   float(np.clip(0.5 * (s[0] - mean[0]), -8, 14)))  # (dark is mostly shade)
    return float(L), *(float(v) for v in mean[1:] + share * (s - mean)[1:])


def nearest(blocks, target: tuple, coloured: bool = False) -> str:
    """The one of `blocks` nearest a colour (L*a*b*); `coloured`: it was called by a strong colour."""
    tl, tc = target[0], np.asarray(target[1:])
    ct = float(np.hypot(*tc))

    def cost(ib):
        i, b = ib
        lab = block_lab(b)
        bc = np.asarray(lab[1:])
        cb = float(np.hypot(*bc))
        # what a colour is called by goes first: its hue, then how strong it is, then its lightness
        hue = float(np.sqrt(max(0.0, 2 * (cb * ct - float(bc @ tc)))))
        # a named colour never turns grey: a block with far less colour than asked costs more
        grey = max(0.0, 0.5 * ct - cb) if coloured else 0.0
        return float(np.sqrt((0.7 * (lab[0] - tl)) ** 2 + (cb - ct) ** 2 + (1.9 * hue) ** 2)) + 0.12 * i + 3.0 * grey
    return min(enumerate(blocks), key=cost)[1]
