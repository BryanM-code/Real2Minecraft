"""blueprint: the format's checks (spec) and the builder (build): where walls, roofs and
openings land, that parts do not cut into each other, and that every block is one the
vocabulary (and so the schematic writer) can write."""
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from blueprint import BlueprintError, build, load
from blueprint.minecraft import vocab as V
from blueprint.minecraft.schem import palette_grid, write_schem

EXAMPLE = Path(__file__).resolve().parents[1] / "blueprint" / "examples" / "cottage.json"


def house(**roof):
    """A 9 x 7, one-storey (5-row) box with a roof; walls x 0-8, z 0-6, rows 0-4."""
    return {"masses": [{"id": "main", "x": 0, "z": 0, "w": 9, "d": 7, "y": 0, "storeys": 1, "storey_h": 5,
                        "corner_trim": False, "roof": {"type": "gable", "ridge": "x", "pitch": 1.0,
                                                       "overhang": 1, **roof}}]}


def cell(b, x, y, z):
    """(shape name, material name) at blueprint coordinates."""
    ox, oy, oz = b["origin"]
    s, m = b["shape"][x - ox, y - oy, z - oz], b["material"][x - ox, y - oy, z - oz]
    return V.SHAPES[s], V.MATERIALS[m].removeprefix("minecraft:")


def top(b):
    return b["origin"][1] + np.nonzero(b["shape"].any(axis=(0, 2)))[0].max()


class Spec(unittest.TestCase):
    def test_defaults_are_filled(self):
        bp = load(house())
        m = bp["masses"][0]
        self.assertEqual(m["floors"], [0])
        self.assertEqual(m["plinth"], {"south": 0, "north": 0, "east": 0, "west": 0})
        self.assertEqual(bp["site"]["ground"], [])

    def test_every_problem_is_reported(self):
        bp = house(type="onion")
        bp["materials"] = {"roof": "white_concrete", "colour": "red"}          # concrete has no slabs (glass may)
        bp["openings"] = [{"mass": "main", "side": "south", "kind": "window", "u": 7, "y": 1, "w": 4, "h": 2},
                          {"mass": "nope", "side": "south", "kind": "door", "u": 0, "y": 1}]
        with self.assertRaises(BlueprintError) as e:
            load(bp)
        msg = str(e.exception)
        for part in ("roof.type", "'white_concrete' has no", "materials.colour", "off the 9-block wall",
                     "no mass 'nope'"):
            self.assertIn(part, msg)


class Walls(unittest.TestCase):
    def test_ring_floor_and_hollow(self):
        b = build(house())
        self.assertEqual(cell(b, 0, 2, 0), ("full", "birch_planks"))
        self.assertEqual(cell(b, 4, 0, 3), ("full", "spruce_planks"))       # the floor plate
        self.assertEqual(cell(b, 4, 2, 3)[0], "air")
        self.assertEqual(b["warnings"], [])

    def test_plinth_per_side(self):
        bp = house()
        bp["masses"][0]["plinth"] = {"south": 2}
        b = build(bp)
        self.assertEqual(cell(b, 4, 1, 6)[1], "stone_bricks")
        self.assertEqual(cell(b, 4, 2, 6)[1], "birch_planks")
        self.assertEqual(cell(b, 4, 1, 0)[1], "birch_planks")


class Roofs(unittest.TestCase):
    def test_gable_pitch_one(self):
        # roof z -1..7 (9 rows): stairs climb from both eaves, a block and a slab cap on the ridge
        b = build(house())
        self.assertEqual(cell(b, 4, 4, 7), ("stairs_north", "deepslate_tiles"))   # the eave overhang
        self.assertEqual(cell(b, 4, 5, 6), ("stairs_north", "deepslate_tiles"))   # over the wall
        self.assertEqual(cell(b, 4, 5, 0), ("stairs_south", "deepslate_tiles"))
        self.assertEqual(cell(b, 4, 7, 3), ("full", "deepslate_tiles"))
        self.assertEqual(cell(b, 4, 8, 3), ("slab_bottom", "deepslate_tiles"))
        self.assertEqual(top(b), 8)
        self.assertEqual(cell(b, 0, 6, 3), ("full", "birch_planks"))              # the gable end

    def test_half_pitch_slabs_and_no_slit_over_walls(self):
        b = build(house(pitch=0.5))
        self.assertEqual(cell(b, 4, 4, 7), ("slab_bottom", "deepslate_tiles"))
        self.assertEqual(cell(b, 4, 4, 6), ("full", "deepslate_tiles"))           # top slab over the wall
        self.assertEqual(cell(b, 4, 5, 5), ("slab_bottom", "deepslate_tiles"))
        self.assertEqual(top(b), 6)

    def test_hip_and_flat(self):
        b = build(house(type="hip"))
        self.assertEqual(cell(b, -1, 4, 3), ("stairs_east", "deepslate_tiles"))
        b = build(house(type="flat"))
        self.assertEqual(cell(b, 0, 5, 3), ("full", "birch_planks"))              # parapet
        self.assertEqual(cell(b, 4, 5, 3), ("slab_bottom", "deepslate_tiles"))    # deck

    def test_a_lower_roof_never_cuts_a_taller_wall(self):
        bp = house()
        bp["masses"].append({"id": "low", "x": 9, "z": 0, "w": 6, "d": 7, "y": 0, "walls": 3,
                             "roof": {"type": "gable", "ridge": "x", "pitch": 1.0, "overhang": 1}})
        b = build(bp)
        for y in range(0, 5):
            self.assertEqual(cell(b, 8, y, 3), ("full", "birch_planks"))


class Openings(unittest.TestCase):
    def test_u_counts_from_the_left_seen_from_outside(self):
        bp = house()
        bp["openings"] = [{"mass": "main", "side": s, "kind": "window", "u": 1, "y": 2, "w": 1, "h": 1,
                           "frame": False, "sill": False} for s in ("south", "north", "east", "west")]
        b = build(bp)
        for x, z in ((1, 6), (7, 0), (8, 5), (0, 1)):         # south: x0+1; north: x1-1; east: z1-1; west: z0+1
            self.assertEqual(cell(b, x, 2, z), ("pane", "glass"), (x, z))

    def test_window_frame_mullion_sill_shutters(self):
        bp = house()
        bp["openings"] = [{"mass": "main", "side": "south", "kind": "window", "u": 2, "y": 1, "w": 3, "h": 2,
                           "mullions": [1], "shutters": True}]
        b = build(bp)
        self.assertEqual(cell(b, 2, 1, 6), ("pane", "glass"))
        self.assertEqual(cell(b, 3, 1, 6), ("full", "spruce_planks"))            # mullion
        self.assertEqual(cell(b, 1, 2, 6), ("full", "spruce_planks"))            # frame
        self.assertEqual(cell(b, 3, 0, 7), ("stairs_top_north", "spruce_planks"))  # sill, outside
        self.assertEqual(cell(b, 1, 1, 7), ("trapdoor_open_north", "spruce_planks"))

    def test_door_writes_both_halves_and_garage_is_recessed(self):
        bp = house()
        bp["openings"] = [{"mass": "main", "side": "south", "kind": "door", "u": 4, "y": 1},
                          {"mass": "main", "side": "east", "kind": "garage", "u": 1, "y": 0, "w": 3, "h": 3}]
        b = build(bp)
        grid, names = palette_grid(b["shape"], b["material"])
        doors = sorted(n for n in (names[i] for i in np.unique(grid)) if "door" in n)
        self.assertEqual([("half=lower" in n, "half=upper" in n) for n in doors], [(True, False), (False, True)])
        self.assertEqual(cell(b, 8, 1, 4)[0], "air")
        self.assertEqual(cell(b, 7, 1, 4), ("full", "white_concrete"))


class Features(unittest.TestCase):
    def test_chimney_and_skylight(self):
        bp = house(pitch=0.5)
        bp["features"] = [{"kind": "chimney", "x": 1, "z": 2, "w": 2, "d": 2, "top": 9},
                          {"kind": "skylight", "mass": "main", "side": "south", "u": 3, "v": 2, "w": 2, "h": 1}]
        b = build(bp)
        self.assertEqual(cell(b, 1, 8, 2), ("full", "bricks"))
        self.assertEqual(cell(b, 1, 9, 2), ("slab_bottom", "stone_bricks"))
        self.assertEqual(cell(b, 2, 5, 5), ("full", "glass"))                     # roof x -1.. (u 3 = x 2), k 2 = z 5
        self.assertEqual(cell(b, 1, 5, 5)[1], "spruce_planks")                    # its frame


class Site(unittest.TestCase):
    def test_ground_digs_and_masses_clear_their_insides(self):
        bp = house()
        bp["masses"][0]["y"] = -2
        bp["site"] = {"ground": [{"x0": -3, "z0": -3, "x1": 12, "z1": 10, "top": -1},
                                 {"x0": 10, "z0": -3, "x1": 12, "z1": 10, "top": -3}],
                      "bushes": [{"x": 4, "z": 9, "r": 1}]}
        b = build(bp)
        self.assertEqual(cell(b, 4, -1, 3)[0], "air")                             # dug out inside
        self.assertEqual(cell(b, 11, -1, 3)[0], "air")                            # the lower pad dug the higher
        self.assertEqual(cell(b, 11, -3, 3), ("full", "grass_block"))
        self.assertEqual(cell(b, 4, 0, 9), ("full", "azalea_leaves"))


class Describe(unittest.TestCase):
    """The helpers that read a vision model's answer (no model needed)."""

    def test_json_is_found_inside_fences_and_prose(self):
        from blueprint.describe import parse_json
        self.assertEqual(parse_json('Sure:\n```json\n{"storeys": 2, "dome": false}\n```'), {"storeys": 2, "dome": False})
        self.assertIsNone(parse_json("no json here"))
        self.assertIsNone(parse_json('{"stor'))                                  # nothing complete in it
        # what a model gets wrong: a cut-off end keeps its complete items, trailing commas go, and
        # keys after a root object closed too early are still its own
        self.assertEqual(parse_json('{"storeys": 2,'), {"storeys": 2})
        self.assertEqual(parse_json('{"a": [1, 2,],}'), {"a": [1, 2]})
        self.assertEqual(parse_json('{"parts": [{"part": "main"}]}, "porch": "front"}'),
                         {"parts": [{"part": "main"}], "porch": "front"})


class Parts(unittest.TestCase):
    """blueprint-1's shapes, roofs, features and decor."""

    def test_round_tower_with_cone_and_finial(self):
        b = build({"masses": [{"id": "t", "x": 0, "z": 0, "w": 7, "d": 7, "shape": "round", "walls": 6, "floors": [0],
                               "roof": {"type": "cone"}}]})
        self.assertEqual(cell(b, 0, 2, 0)[0], "air")                    # a round shape leaves the corners
        self.assertEqual(cell(b, 3, 2, 0)[0], "full")                   # the middle of its edge is wall
        self.assertEqual(cell(b, 3, top(b), 3)[0], "fence")             # the finial
        self.assertEqual(b["warnings"], [])

    def test_dome_shell_rises_and_is_hollow(self):
        b = build({"masses": [{"id": "m", "x": 0, "z": 0, "w": 13, "d": 13, "walls": 5, "floors": [0],
                               "roof": {"type": "flat", "overhang": 0}}],
                   "features": [{"kind": "dome", "mass": "m"}]})
        self.assertGreaterEqual(top(b), 5 + 1 + 4)
        self.assertEqual(cell(b, 6, 8, 6)[0], "air")                    # inside the shell

    def test_portico_columns_and_pediment(self):
        bp = house()
        bp["masses"][0]["walls"] = 6
        bp["features"] = [{"kind": "portico", "mass": "main", "side": "south", "u": 2, "w": 5, "depth": 2, "columns": 3}]
        b = build(bp)
        self.assertEqual(cell(b, 2, 2, 8), ("full", "smooth_quartz"))   # a column at the outer edge
        self.assertEqual(cell(b, 4, 2, 7)[0], "air")                    # the porch under the roof is open
        self.assertEqual(cell(b, 4, 7, 8), ("full", "spruce_planks"))   # the pediment's face
        self.assertEqual(cell(b, 4, 7, 9)[0], "slab_top")               # its slope, one block out

    def test_battlements_alternate(self):
        b = build({"masses": [{"id": "c", "x": 0, "z": 0, "w": 6, "d": 6, "walls": 4, "floors": [0],
                               "roof": {"type": "flat", "battlements": True, "overhang": 0}}]})
        row = [cell(b, x, 5, 0)[0] for x in range(6)]
        self.assertEqual(row, ["full", "air"] * 3)

    def test_curtain_wall_is_glass_in_a_grid(self):
        b = build({"materials": {"window": "light_blue_stained_glass"},
                   "masses": [{"id": "o", "x": 0, "z": 0, "w": 9, "d": 7, "storeys": 2, "storey_h": 4, "decor": ["curtain"],
                               "roof": {"type": "flat", "overhang": 0}}]})
        self.assertEqual(cell(b, 2, 2, 6)[1], "light_blue_stained_glass")
        self.assertEqual(cell(b, 4, 2, 6)[1], "spruce_planks")          # a mullion every 4

    def test_roof_types_and_parts_all_build(self):
        for t in ("pyramid", "cross_gable", "mansard", "gambrel", "sawtooth", "spire", "cone", "dome", "pagoda"):
            b = build({"masses": [{"id": "m", "x": 0, "z": 0, "w": 12, "d": 10, "walls": 5, "floors": [0],
                                   "roof": {"type": t}}]})
            self.assertGreater(b["blocks"], 0, t)
        bp = house()
        bp["features"] = [{"kind": k, "mass": "main", "side": "south", "u": 1, "w": 4} for k in ("porch", "balcony", "bay", "awning")]
        bp["features"] += [{"kind": "dormer", "mass": "main", "side": "south", "u": 3},
                           {"kind": "stack", "x": 12, "z": 3, "top": 14}, {"kind": "sails", "mass": "main", "side": "south"},
                           {"kind": "gallery", "mass": "main", "y": 4}, {"kind": "lantern", "mass": "main"},
                           {"kind": "canopy", "x0": 0, "z0": 9, "x1": 8, "z1": 14, "top": 4}]
        bp["openings"] = [{"mass": "main", "side": "east", "kind": "arch", "u": 2, "y": 1, "w": 3, "h": 3},
                          {"mass": "main", "side": "west", "kind": "window", "u": 2, "y": 1, "w": 3, "h": 3, "style": "lancet"}]
        self.assertGreater(build(bp)["blocks"], 0)


class Compose(unittest.TestCase):
    """The style-aware form + style + kind (+ a measurement) -> a valid blueprint-1."""

    def check(self, form, style, kind, measure=None):
        from blueprint.compose import compose
        bp = compose(form, style, kind, measure)
        load(bp)
        b = build(bp)
        self.assertEqual(b["warnings"], [], (style, kind))
        return bp, b

    def test_house_church_capitol_skyscraper_lighthouse(self):
        _, b = self.check({"parts": [{"part": "main", "share": 60, "storeys": 2, "roof": "gable", "windows_across": 2,
                                      "front": {"door": True, "ground_windows": 1}},
                                     {"part": "wing", "share": 40, "storeys": 1, "roof": "hip", "front_offset": "forward"}],
                           "porch": "front", "garage": {"doors": 2, "wall": "right"}, "chimneys": 1, "dormers": 2,
                           "wall": {"material": "wood_siding", "colour": "cream"}}, "suburban", "house",
                          {"width_m": 16, "height_m": 9, "depth_m": 10})
        bp, _ = self.check({"parts": [{"part": "main", "storeys": 1, "roof": "gable", "ridge": "perpendicular",
                                       "window_style": "lancet", "pitch": "steep"}],
                            "spire": True, "buttresses": True}, "gothic", "church")
        self.assertTrue(any(m["roof"]["type"] == "spire" for m in bp["masses"]))
        bp, _ = self.check({"parts": [{"part": "main", "share": 100, "storeys": 3, "roof": "dome"}],
                            "portico": {"columns": 6, "pediment": True}, "dome": {"size": "large", "drum": True},
                            "symmetric": True}, "neoclassical", "capitol")
        self.assertEqual(sorted(f["kind"] for f in bp["features"] if f["kind"] in ("dome", "portico")), ["dome", "portico"])
        bp, b = self.check({"parts": [{"part": "main", "storeys": 60, "roof": "flat", "window_style": "curtain"}],
                            "tiers": [40, 12, 8], "crown": "spire"}, "art_deco", "skyscraper", {"height_m": 240})
        self.assertGreaterEqual(len(bp["masses"]), 3)
        self.assertLessEqual(max(b["dims"]), 384)
        bp, _ = self.check({"parts": [{"part": "tower", "shape": "round", "storeys": 6}]}, "victorian", "lighthouse")
        self.assertEqual({f["kind"] for f in bp["features"]} >= {"gallery", "lantern"}, True)

    def test_aliases_and_junk(self):
        from blueprint.compose import kind_of, style_of
        self.assertEqual((kind_of("bank"), kind_of("Cathedral"), kind_of("zeppelin")), ("office", "church", "other"))
        self.assertEqual((style_of("Georgian"), style_of("queen-anne"), style_of("??")), ("colonial", "victorian", "other"))
        self.check({}, None, None)
        self.check({"parts": "lots", "towers": [1], "dome": "yes"}, "baroque", "palace")

    def test_narrow_parts_keep_their_shop_windows_off_the_door(self):
        # a shopping mall measured a few metres wide (its cut-out only the entrance): parts 3 to 6 blocks
        # wide, each with a door and a wide window; this blueprint failed to load
        part = {"storeys": 1, "roof": "flat", "windows_across": 4, "window_style": "ribbon",
                "front": {"door": True, "ground_windows": 4, "wide_window": True}}
        form = {"parts": [{**part, "part": "wing", "share": 30, "width_m": 15},
                          {**part, "part": "tower", "share": 25, "width_m": 12, "storeys": 2, "forward_m": 3},
                          {**part, "part": "wing", "share": 45, "width_m": 22}]}
        bp, _ = self.check(form, "modern", "shop", {"width_m": 2.7, "depth_m": 6.2, "height_m": 4.4, "mask_aspect": 1.02})
        for m in bp["masses"]:
            doors = [o for o in bp["openings"] if o["mass"] == m["id"] and o["side"] == "south" and o["kind"] == "door"]
            wins = [o for o in bp["openings"] if o["mass"] == m["id"] and o["side"] == "south" and o["kind"] == "window"
                    and o["y"] < 4]
            for d in doors:
                for o in wins:
                    self.assertFalse(o["u"] < d["u"] + d["w"] and d["u"] < o["u"] + o["w"], (m["id"], d, o))

    def test_a_part_made_lower_keeps_only_the_floors_under_its_top(self):
        from blueprint.compose import compose
        form = {"parts": [{"part": "main", "storeys": 4, "roof": "flat"}]}
        bp = compose(form, "brutalist", "parking", adjust={"parts": {"0": {"height": 0.6}}})
        m = bp["masses"][0]
        self.assertTrue(m["floors"] and all(f < m["walls"] - 2 for f in m["floors"]), (m["floors"], m["walls"]))
        load(bp)

    def test_openings_that_do_not_fit_are_dropped_and_noted(self):
        from blueprint.compose import _fit_openings
        masses = [{"id": "a", "w": 3, "d": 5, "walls": 4}]
        conflicts = []
        kept = _fit_openings([{"mass": "a", "side": "south", "kind": "window", "u": 1, "y": 1, "w": 3, "h": 2},
                              {"mass": "a", "side": "east", "kind": "window", "u": 1, "y": 1, "w": 3, "h": 2},
                              {"mass": "a", "side": "east", "kind": "window", "u": 1, "y": 2, "w": 1, "h": 3}],
                             masses, conflicts)
        self.assertEqual([(o["side"], o["w"]) for o in kept], [("east", 3)])
        self.assertEqual(len(conflicts), 2)

    def test_style_palettes_are_real_blocks(self):
        from blueprint.spec import material_index
        from blueprint.styles import STYLES
        for style, st in STYLES.items():
            for role, block in st["palette"].items():
                self.assertIsNotNone(material_index(block), (style, role, block))


class NewParts(unittest.TestCase):
    """Pagoda tiers, crow-stepped gables, rows of houses, podiums and crowns, hidden roofs,
    roofs decided by their ends, and mirroring."""

    def masses(self, bp):
        return {m["id"]: m for m in bp["masses"]}

    def test_pagoda_tiers_show_their_walls(self):
        from blueprint.compose import compose
        bp = compose({"parts": [{"part": "main", "storeys": 4, "roof": "pagoda"}], "flared_eaves": True},
                     "chinese", "tower", {"width_m": 20, "height_m": 40, "depth_m": 20})
        ms = self.masses(bp)
        tiers = [ms["p0"]] + [ms[f"tier{k}"] for k in range(1, 4)]
        self.assertIn("platform", ms)
        self.assertTrue(all(t["roof"]["skirt"] > 0 for t in tiers[:-1]) and not tiers[-1]["roof"].get("skirt"))
        b = build(bp)
        self.assertEqual(b["warnings"], [])
        for t in tiers[1:]:                                  # each tier's wall, mid-height, is wall, not roof
            x, y, z = t["x"] + t["w"] // 2, t["y"] + t["walls"] // 2, t["z"] + t["d"] - 1
            self.assertNotEqual(cell(b, x, y, z)[1], bp["materials"]["roof"], t["id"])
        self.assertTrue(any(f["kind"] == "finial" for f in bp["features"]))
        last = tiers[-1]
        cx, cz = (2 * last["x"] + last["w"] - 1) // 2, (2 * last["z"] + last["d"] - 1) // 2
        self.assertEqual(cell(b, cx, top(b), cz)[0], "fence")

    def test_a_skirt_leaves_the_middle_open(self):
        bp = house(type="pagoda", pitch=0.5, overhang=2, skirt=3)
        b = build(bp)
        self.assertEqual(top(b), 6)
        self.assertEqual(cell(b, 4, 5, 3), ("air", "air"))   # no roof over the middle
        # a curled corner: a pagoda's eave stands out one more than its overhang
        self.assertEqual([cell(b, -3, y, -3)[0] for y in (4, 5, 6)], ["full", "full", "slab_bottom"])

    def test_stepped_gables_rise_above_the_roof(self):
        bp = {"masses": [{"id": "m", "x": 0, "z": 0, "w": 9, "d": 12, "y": 0, "walls": 8, "storey_h": 4,
                          "roof": {"type": "gable", "ridge": "z", "pitch": 1.0, "overhang": 0, "gable_end": "stepped"}}]}
        b = build(bp)
        self.assertEqual(b["warnings"], [])
        heights = []
        for x in range(9):                                   # the front wall's top in each column
            ys = [y for y in range(0, top(b) + 1) if cell(b, x, y, 11)[0] == "full"]
            heights.append(max(ys))
        self.assertEqual(heights, heights[::-1])            # symmetric
        self.assertEqual(heights[0], heights[1])            # steps two blocks wide
        self.assertGreater(heights[4], heights[0])
        self.assertEqual(cell(b, 4, heights[4] + 1, 11)[0], "slab_bottom")   # each step capped
        with self.assertRaises(BlueprintError):
            load(dict(bp, masses=[dict(bp["masses"][0], roof={"type": "gable", "gable_end": "curly"})]))

    def test_a_row_of_houses(self):
        from blueprint.compose import compose
        bp = compose({"parts": [{"part": "main", "storeys": s} for s in (4, 5, 4, 3, 5)], "units": 5,
                      "gables": "stepped", "wall": {"material": "brick"}}, "dutch", "townhouse")
        houses = sorted((m for m in bp["masses"] if m["id"][0] == "p"), key=lambda m: m["x"])
        self.assertEqual(len(houses), 5)
        for a, c in zip(houses, houses[1:]):
            self.assertEqual(c["x"], a["x"] + a["w"] - 1)     # a shared party wall
        self.assertTrue(all(m["roof"]["gable_end"] == "stepped" and m["roof"]["ridge"] == "z" for m in houses))
        self.assertGreater(len({(m.get("materials") or {}).get("wall") for m in houses}), 1)
        doors = [o for o in bp["openings"] if o["kind"] == "door"]
        self.assertEqual(sorted(o["mass"] for o in doors), sorted(m["id"] for m in houses))
        self.assertEqual(build(bp)["warnings"], [])
        terrace = compose({"parts": [{"part": "main", "storeys": 2, "roof": "gable"}], "units": 4, "gables": "side",
                           "chimneys": 1}, "victorian", "townhouse")
        self.assertEqual(sum(1 for f in terrace["features"] if f["kind"] == "chimney"), 3)   # one per party wall

    def test_podium_and_crowns(self):
        from blueprint.compose import compose
        form = {"parts": [{"part": "main", "storeys": 30, "roof": "not_visible"}], "podium": {"storeys": 3}}
        for crown, expect in (("spire", "spire"), ("flat", "crown"), ("pinnacles", "pinnacle3")):
            bp = compose(dict(form, crown=crown), "art_deco", "skyscraper")
            ms = self.masses(bp)
            self.assertIn(expect, ms, crown)
            self.assertGreater(ms["podium"]["w"], ms["p0"]["w"])
            self.assertEqual(ms["p0"]["y"], ms["podium"]["y"] + ms["podium"]["walls"])
            self.assertEqual(build(bp)["warnings"], [])
        doors = [o for o in bp["openings"] if o["kind"] == "door"]
        self.assertEqual([o["mass"] for o in doors], ["podium"])

    def test_hidden_roofs_and_roof_ends(self):
        from blueprint.compose import compose

        def roof(part, style="suburban", kind="house"):
            return compose({"parts": [dict(part, part="main")]}, style, kind)["masses"][0]["roof"]["type"]
        self.assertEqual(roof({"roof": "not_visible"}, "international", "office"), "flat")
        self.assertEqual(roof({"roof": "not_visible"}, "victorian", "house"), "cross_gable")
        self.assertEqual(roof({"roof": "gable", "roof_ends": "slope"}), "hip")
        self.assertEqual(roof({"roof": "hip", "roof_ends": "triangle"}), "gable")

    def test_mirror_flips_the_build(self):
        from blueprint.compose import mirror
        bp = {"masses": [{"id": "a", "x": 0, "z": 0, "w": 9, "d": 7, "storeys": 2, "storey_h": 5,
                          "roof": {"type": "gable", "ridge": "x"}},
                         {"id": "b", "x": 9, "z": 2, "w": 6, "d": 5, "storeys": 1, "storey_h": 5,
                          "roof": {"type": "shed", "high": "west", "pitch": 0.5}}],
              "openings": [{"mass": "a", "side": "south", "kind": "window", "u": 1, "y": 6, "w": 3, "h": 2, "mullions": [0]},
                           {"mass": "b", "side": "east", "kind": "door", "u": 1, "y": 1}],
              "features": [{"kind": "chimney", "x": 1, "z": 3, "top": 14}]}
        b1, b2 = build(bp), build(mirror(bp))
        self.assertTrue(np.array_equal(b1["shape"] != 0, (b2["shape"] != 0)[::-1]))
        self.assertEqual(mirror(bp)["openings"][1]["side"], "west")


class Segment(unittest.TestCase):
    """The building's pixels from a label map (no model needed)."""

    def test_boxed_building_hidden_ends_and_specks(self):
        from blueprint.segment import main_building
        lab = np.full((100, 200), 2, np.int16)            # sky
        lab[40:90, 50:130] = 1                            # the building
        lab[40:90, 0:20] = 1                              # a neighbour, outside the box
        lab[30:95, 130:150] = 4                           # a tree hiding its right end
        lab[10:12, 60:62] = 1                             # a speck
        out = main_building(lab, (240, 0, 750, 1000))     # x 48-150 px
        self.assertTrue(out["ok"])
        self.assertFalse(out["mask"][:, :40].any())       # not the neighbour
        self.assertFalse(out["mask"][10:12, 60:62].any())  # not the speck
        self.assertEqual(out["frame"][2], 150)            # carried out behind the tree
        self.assertTrue(out["occluders"][50, 140])
        self.assertGreater(out["occluded"], 0.1)

    def test_lab(self):
        from blueprint.segment import lab_colours
        white, black = lab_colours(np.array([[255, 255, 255], [0, 0, 0]]))
        self.assertAlmostEqual(white[0], 100, delta=0.5)
        self.assertAlmostEqual(black[0], 0, delta=0.5)


class Score(unittest.TestCase):
    """The computer measures on made-up silhouettes."""

    def side(self, mask, win=None, hidden=None):
        from blueprint.score import boxes_of, facts, frame_of
        rgb = np.full(mask.shape + (3,), 180, np.uint8)
        frame = frame_of(mask | (hidden if hidden is not None else False))
        out = facts(rgb, mask, frame, hidden, win)
        if win is not None:
            out["openings"] = {"window": boxes_of(win, frame), "door": [], "garage": []}
        return out

    def house(self, w=60, h=40, roof=15, flip=False):
        m = np.zeros((100, 100), bool)
        m[90 - h:90, 20:20 + w] = True
        for k in range(roof):                             # a roof leaning to one side
            m[90 - h - k, 20 + k * 2:20 + w // 2 + k] = True
        return m[:, ::-1] if flip else m

    def test_the_same_scores_one(self):
        from blueprint.score import compare
        m = self.house()
        win = np.zeros_like(m)
        win[60:70, 30:40] = win[60:70, 50:60] = True
        s = compare(self.side(m, win), self.side(m, win))
        for k in ("outline", "proportions", "roof_line", "windows", "colour"):
            self.assertAlmostEqual(s[k][0], 1.0, places=3, msg=k)

    def test_hidden_pixels_do_not_count(self):
        from blueprint.score import compare
        full = self.house()
        hid = np.zeros_like(full)
        hid[55:90, 60:78] = True                          # a tree in front
        seen = full & ~hid
        self.assertAlmostEqual(compare(self.side(seen, hidden=hid), self.side(full))["outline"][0], 1.0, places=2)

    def test_diagnose(self):
        from blueprint.score import diagnose
        photo = self.side(self.house())
        self.assertEqual(diagnose(photo, self.side(self.house(w=40, h=60)))["shape"], "taller")
        self.assertGreater(diagnose(photo, self.side(self.house(flip=True)))["mirror_gain"], 0.04)


class Edits(unittest.TestCase):
    """The evaluator's corrections stay inside what compose can build."""

    def state(self):
        from blueprint.edits import initial
        return initial({"style": "suburban", "kind": "house", "form": {
            "parts": [{"part": "main", "storeys": 2, "roof": "gable", "windows_across": 3, "front": {"door": True}},
                      {"part": "tower", "storeys": 1, "roof": "hip"}], "garage": {"doors": 1, "wall": "right"}}})

    def test_pitch_steps_to_a_limit(self):
        from blueprint.compose import compose
        from blueprint.edits import apply
        s = self.state()
        pitches = []
        for _ in range(3):
            bp = compose(s["form"], s["style"], s["kind"], adjust=s["adjust"])
            s, note = apply(s, {"op": "pitch", "part": 0, "delta": 1}, bp)
            pitches.append(note or s["adjust"]["pitch"]["0"])
        self.assertEqual(pitches[:2], [2.0, 3.0])
        self.assertIn("72 degrees", pitches[2])

    def test_every_edit_builds(self):
        from blueprint.compose import compose
        from blueprint.edits import FEATURE_ON, apply
        s0 = self.state()
        edits = [{"op": "style", "value": "tudor"}, {"op": "kind", "value": "cottage"}, {"op": "storeys", "part": 1, "delta": 1},
                 {"op": "roof", "part": 1, "value": "mansard"}, {"op": "ridge", "part": 0}, {"op": "width", "factor": 1.25},
                 {"op": "height", "factor": 0.8}, {"op": "depth", "factor": 1.25}, {"op": "share", "part": 0, "factor": 1.25},
                 {"op": "mirror"}, {"op": "add_part", "role": "annex", "side": "left"}, {"op": "remove_part", "part": 1},
                 {"op": "windows", "delta": -1}, {"op": "colour", "role": "wall", "value": "red"},
                 {"op": "colour", "role": "roof", "value": "green"}, {"op": "wall_material", "value": "stone"},
                 {"op": "skylights_on", "part": 1}, {"op": "units", "delta": 2}, {"op": "garage_wall", "value": "left"}]
        edits += [{"op": "feature", "name": n, "on": on} for n in FEATURE_ON for on in (True, False)]
        for e in edits:
            s, note = apply(s0, e)
            self.assertIsNone(note, e)
            bp = compose(s["form"], s["style"], s["kind"], adjust=s["adjust"])
            self.assertEqual(build(bp)["warnings"], [], e)
        s, _ = apply(s0, {"op": "feature", "name": "towers", "on": False})
        self.assertEqual([p["part"] for p in s["form"]["parts"]], ["main", "wing"])
        self.assertTrue(apply(s0, {"op": "roof", "part": 0, "value": "onion"})[1].startswith("invalid"))


class Vision(unittest.TestCase):
    def test_boxes_survive_a_cut_off_answer(self):
        from blueprint.vision import boxes
        text = ('```json\n[{"bbox_2d": [10, 20, 30, 40], "label": "window"}, {"bbox_2d": [50, 20, 70, 60], '
                '"label": "door"}, {"bbox_2d": [80, 20, 9')
        self.assertEqual([b["label"] for b in boxes(text)], ["window", "door"])


class PhotoCamera(unittest.TestCase):
    """Builds drawn from where the photo was taken."""

    def test_the_side_is_the_models_and_the_rest_is_measured(self):
        from blueprint.camera import from_measure
        m = {"width_m": 10.0, "height_m": 6.0, "distance_m": 20.0, "camera_yaw_deg": 44.0, "camera_pitch_deg": 0.0}
        right, left = from_measure("right", m), from_measure("left", m)
        self.assertEqual((right["yaw"], left["yaw"], from_measure("none", m)["yaw"]), (-44.0, 44.0, 0.0))
        self.assertAlmostEqual(right["dist"], 2.0)
        self.assertAlmostEqual(right["eye"], 0.3)                      # level with the building's middle
        low = from_measure("right", dict(m, camera_pitch_deg=-30.0))    # a view up from the street
        self.assertGreater(low["eye"], 0.0)                             # is never from under the ground

    def test_a_picture_shows_whose_blocks_and_what(self):
        from blueprint.build import LABELS
        from blueprint.camera import picture
        bp = house()
        bp["openings"] = [{"mass": "main", "side": "south", "kind": "window", "u": 2, "y": 1, "w": 3, "h": 2}]
        b = build(bp)
        pic = picture(b, {"yaw": 0.0, "eye": 0.2, "dist": 2.0, "tilt": 0.0}, 128)
        seen = {LABELS[k] for k in np.unique(pic["labels"]) if k >= 0}
        self.assertTrue({"wall", "window", "roof"} <= seen)
        self.assertNotIn("floor", seen - {"floor"})
        self.assertEqual(set(np.unique(pic["parts"])) - {-1, 0}, {1})
        rows = np.flatnonzero((pic["rgba"][..., 3] > 0).any(1))
        glass = np.flatnonzero((pic["labels"] == LABELS.index("window")).any(1))
        self.assertGreater(glass.min(), rows.min())                     # the window under the roof

    def test_the_fit_finds_the_camera_a_picture_was_taken_from(self):
        from blueprint.camera import LEEWAY, fit, picture
        from blueprint.score import facts, frame_of
        b = build(house())
        true = {"yaw": -38.0, "eye": 0.5, "dist": 1.6, "tilt": 0.5}
        rgba = picture(b, true, 256)["rgba"]
        mask = rgba[..., 3] > 0
        start = dict(true, yaw=-28.0, eye=0.3)
        cam, like = fit(b["shape"] > 0, facts(rgba[..., :3], mask, frame_of(mask)), start)
        self.assertGreater(like, 0.9)
        self.assertLessEqual(abs(cam["yaw"] - true["yaw"]), LEEWAY["yaw"])       # and it stays near its start


class Judging(unittest.TestCase):
    def test_a_correction_is_judged_by_what_it_should_move(self):
        from blueprint.refine import own_gain
        before = {"scores": {"outline": (0.6, 0), "windows": (0.2, 0), "garages": (0.0, 0)}}
        after = {"scores": {"outline": (0.7, 0), "windows": (0.0, 0), "garages": (1.0, 0)}}
        self.assertAlmostEqual(own_gain({"op": "height"}, before, after), 0.1)          # not for its windows
        self.assertAlmostEqual(own_gain({"op": "garage_doors"}, before, after), 1.0)
        self.assertAlmostEqual(own_gain({"op": "windows"}, before, after), -0.2)


class Colours(unittest.TestCase):
    """Colour words and the photo's own colours -> blocks."""

    def test_shade_does_not_change_what_a_colour_is_called(self):
        from blueprint.materials import WALLS, match
        self.assertEqual(match(WALLS["wood_siding"], "white", (18, -2, -4)), "smooth_quartz")       # in shade
        self.assertEqual(match(WALLS["wood_siding"], "green", (28, 0, -5)), "green_terracotta")
        self.assertEqual(match(WALLS["brick"], "red brick", (23, 5, 0)), "bricks")

    def test_the_photo_picks_the_shade(self):
        from blueprint.materials import colour_target
        pale, strong = colour_target("yellow", (85, 3, 24)), colour_target("yellow", (75, 6, 55))
        self.assertLess(pale[2], strong[2])
        self.assertEqual(colour_target("", None), None)

    def test_parts_keep_their_own_walls(self):
        from blueprint.compose import compose
        bp = compose({"wall": {"material": "wood_siding", "colour": "white"}, "roof_colour": "grey", "parts": [
            {"part": "main", "storeys": 2, "lower_wall": {"material": "brick", "colour": "red"}},
            {"part": "wing", "storeys": 1, "wall": {"material": "stone", "colour": "grey"}, "roof_colour": "red"}]},
            "suburban", "house")
        main, wing = bp["masses"][:2]
        self.assertEqual(main["lower_wall"], {"rows": main["storey_h"], "block": "bricks"})
        self.assertNotIn("wall", main.get("materials") or {})
        self.assertNotEqual(wing["materials"]["wall"], bp["materials"]["wall"])
        self.assertNotEqual(wing["materials"]["roof"], bp["materials"]["roof"])
        b = build(bp)
        z = main["z"] + main["d"] - 1
        self.assertEqual(at(b, main["x"] + 1, main["y"] + 1, z)[1], "bricks")
        self.assertEqual(at(b, main["x"] + 1, main["y"] + main["walls"] - 1, z)[1], bp["materials"]["wall"])


class PhotoShapes(unittest.TestCase):
    """Shapes a photo's features ask for: leaning walls, curved fronts and gables, bell storeys,
    cornices, signs, thick columns."""

    def made(self, form, style="other", kind="house"):
        from blueprint.compose import compose
        bp = compose(form, style, kind)
        b = build(bp)
        self.assertEqual(b["warnings"], [])
        return bp, b

    def test_a_tapered_tower_narrows(self):
        from blueprint.build import footprint
        bp, _ = self.made({"tapered": True, "parts": [{"part": "tower", "shape": "round", "storeys": 6, "roof": "dome"}]},
                          kind="lighthouse")
        m = bp["masses"][0]
        rows = [len(footprint(m, j)) for j in range(m["walls"])]
        self.assertEqual(rows, sorted(rows, reverse=True))
        self.assertLess(rows[-1], rows[0])

    def test_a_curved_front_bows_out(self):
        from blueprint.build import _along
        bp, _ = self.made({"curved_front": True, "parts": [{"part": "main", "storeys": 3, "roof": "flat"}]})
        m = bp["masses"][0]
        self.assertEqual(m["shape"], "bowed")
        self.assertGreater(_along(m, "south", m["w"] // 2, 1)[1], _along(m, "south", 0, 1)[1])
        bp, _ = self.made({"curved_front": True, "parts": [{"part": "main", "storeys": 2, "roof": "gable"}]})
        self.assertIn("curved front", " ".join(bp["meta"]["conflicts"]))

    def test_a_bell_storey_is_open(self):
        bp, _ = self.made({"belfry": True, "parts": [{"part": "main", "storeys": 2, "roof": "gable"},
                                                     {"part": "tower", "storeys": 5, "roof": "pyramid", "share": 30}]},
                          "romanesque", "church")
        arches = [o for o in bp["openings"] if o["kind"] == "arch"]
        self.assertEqual({o["side"] for o in arches}, {"south", "north", "east", "west"})
        self.assertEqual({o["mass"] for o in arches}, {"p1"})

    def test_cornice_sign_columns_and_gable(self):
        flat = {"parts": [{"part": "main", "storeys": 2, "roof": "flat", "windows_across": 4, "front": {"door": True}}]}
        bp, _ = self.made(dict(flat, cornice=True, sign=True), kind="shop")
        self.assertIn("cornice", bp["masses"][0]["decor"])
        self.assertIn("sign", [f["kind"] for f in bp["features"]])
        bp, _ = self.made(dict(flat, giant_columns=True, portico={"columns": 4, "pediment": True}), "neoclassical",
                          "government")
        self.assertEqual([f["thick"] for f in bp["features"] if f["kind"] == "portico"], [2])
        bp, _ = self.made({"curved_gable": True, "parts": [{"part": "main", "storeys": 3, "roof": "gable",
                                                            "ridge": "perpendicular"}]}, "dutch", "townhouse")
        self.assertEqual(bp["masses"][0]["roof"]["gable_end"], "curved")

    def test_looks_go_to_their_parts(self):
        from blueprint.edits import with_looks
        form = {"wall": {"material": "brick", "colour": "red"}, "parts": [{"part": "main"}, {"part": "wing"}]}
        looks = {"parts": [{"wall": {"material": "brick", "colour": "brown"}, "trim_colour": "white", "columns": "none",
                            "ground_floor": {"material": "stone", "colour": "grey"}, "window_shape": "arched"},
                           {"wall": {"material": "stucco", "colour": "white"}, "roof_colour": "red"}],
                 "features": {"cornice": True, "tapered": False}}
        got = with_looks(form, looks)
        self.assertEqual((got["wall"]["colour"], got["trim_colour"]), ("red", "white"))   # the form's wall stands
        self.assertEqual(got["parts"][0]["lower_wall"]["material"], "stone")
        self.assertNotIn("wall", got["parts"][0])
        self.assertEqual((got["parts"][1]["wall"]["material"], got["parts"][1]["roof_colour"]), ("stucco", "red"))
        self.assertEqual(got["parts"][0]["window_style"], "arched")
        self.assertTrue(got["cornice"])
        self.assertNotIn("tapered", got)
        self.assertEqual(with_looks(form, None), form)


class PerPart(unittest.TestCase):
    """The form's version 3: each part's size, level, offset, roof slope and garage doors."""

    FORM = {"parts": [
        {"part": "main", "width_m": 8, "depth_m": 8, "storeys": 2, "eave_m": 6, "floor_m": 0, "forward_m": 0,
         "roof": "gable", "ridge": "parallel", "pitch_deg": 30, "windows_across": 2,
         "front": {"door": True, "ground_windows": 1, "garage_doors": 0}, "side_garage_doors": 0, "base": "none"},
        {"part": "wing", "width_m": 12, "depth_m": 6, "storeys": 2, "eave_m": 4.5, "floor_m": -1.5, "forward_m": 1,
         "roof": "gable", "ridge": "parallel", "pitch_deg": 14, "windows_across": 1,
         "front": {"door": False, "wide_window": True, "garage_doors": 0}, "side_garage_doors": 2, "base": "brick"}],
        "wall": {"material": "wood_siding", "colour": "white"}}

    def compose(self, form=None, **kw):
        import copy as _copy

        from blueprint.compose import compose
        bp = compose(_copy.deepcopy(form or self.FORM), "suburban", "house", **kw)
        load(bp)
        b = build(bp)
        self.assertEqual(b["warnings"], [])
        return bp

    def test_parts_take_their_metres_and_degrees(self):
        bp = self.compose()
        main, wing = bp["masses"][:2]
        self.assertAlmostEqual(wing["w"] / main["w"], 12 / 8, delta=0.2)          # widths by their metres
        self.assertAlmostEqual(wing["d"] / wing["w"], 0.5, delta=0.1)             # depth by its own ratio
        self.assertLess(wing["y"], 0)                                             # a split level, lower
        self.assertLess(wing["walls"], main["walls"])
        self.assertGreater(wing["z"] + wing["d"], main["z"] + main["d"])          # a metre forward
        self.assertEqual((main["roof"]["pitch"], wing["roof"]["pitch"]), (0.5, 0.25))
        self.assertEqual(wing["materials"]["wall_base"], "bricks")
        garages = [o for o in bp["openings"] if o["kind"] == "garage"]
        self.assertEqual([(o["mass"], o["side"]) for o in garages], [(wing["id"], "east")] * 2)
        self.assertEqual(bp["meta"]["form_version"], 3)

    def test_what_does_not_fit_is_reported_or_grown(self):
        import copy as _copy
        form = _copy.deepcopy(self.FORM)
        form["parts"][1].update(depth_m=1.5, side_garage_doors=3)                # three doors on a short end wall
        form["parts"][0].update(windows_across=30, ridge="perpendicular")
        form["dormers"] = 2
        bp = self.compose(form)
        conflicts = " | ".join(bp["meta"]["conflicts"])
        self.assertIn("garage doors need a wall", conflicts)
        self.assertIn("windows across", conflicts)
        self.assertIn("dormers", conflicts)
        wing = bp["masses"][1]
        self.assertEqual(sum(1 for o in bp["openings"] if o["kind"] == "garage" and o["mass"] == wing["id"]), 3)

    def test_pitch_a_quarter_is_half_a_block_every_two(self):
        b = build(house(pitch=0.25))
        self.assertEqual(cell(b, 4, 4, 7), ("slab_bottom", "deepslate_tiles"))
        self.assertEqual(cell(b, 4, 4, 5), ("slab_top", "deepslate_tiles"))
        self.assertEqual(top(b), 5)


class Placement(unittest.TestCase):
    """The photo's openings, placed on the building by MapAnything, on the build's walls."""

    def bp(self, wing_d=10):
        from blueprint.compose import compose
        return compose({"parts": [{"part": "main", "share": 60, "storeys": 2, "roof": "gable", "windows_across": 2,
                                   "front": {"door": True}},
                                  {"part": "wing", "share": 40, "storeys": 1, "roof": "gable"}]}, "suburban", "house",
                       adjust={"parts": {"1": {"depth": wing_d / 10}}})

    OPENINGS = [{"label": "window", "wall": "front", "along": 0.2, "up": 0.6, "w": 0.1, "h": 0.12, "up_wall": 0.75,
                 "h_wall": 0.2, "into": 0.0},
                {"label": "door", "wall": "front", "along": 0.35, "up": 0.15, "w": 0.04, "h": 0.15, "up_wall": 0.2,
                 "h_wall": 0.3, "w_m": 0.9, "h_m": 2.0, "into": 0.0},
                {"label": "door", "wall": "right", "along": 0.3, "up": 0.1, "w": 0.2, "h": 0.15, "along_wall": 0.3,
                 "w_wall": 0.3, "up_wall": 0.25, "h_wall": 0.45, "w_m": 2.6, "h_m": 2.2},
                {"label": "door", "wall": "right", "along": 0.7, "up": 0.1, "w": 0.2, "h": 0.15, "along_wall": 0.72,
                 "w_wall": 0.3, "up_wall": 0.25, "h_wall": 0.45, "w_m": 2.6, "h_m": 2.2}]

    def test_kinds(self):
        from blueprint.facade import kind_of
        self.assertEqual([kind_of(o) for o in self.OPENINGS], ["window", "door", "garage", "garage"])
        self.assertEqual(kind_of({"label": "garage_door", "up": 0.1, "h": 0.2}), "garage")

    def test_openings_land_on_their_walls(self):
        from blueprint.facade import fractions, photo_fractions, place_openings_3d
        from blueprint.score import match3d
        bp, notes = place_openings_3d(self.bp(), self.OPENINGS, "right")
        main, wing = bp["masses"][:2]
        placed = [o for o in bp["openings"] if (o["mass"], o["side"]) in ((main["id"], "south"), (wing["id"], "east"))]
        win = [o for o in placed if o["kind"] == "window" and o["mass"] == main["id"]]
        self.assertTrue(win and all(o["y"] >= main["storey_h"] for o in win))     # on the upper floor
        self.assertEqual([o["y"] for o in placed if o["kind"] == "door"], [1])
        self.assertEqual(sum(1 for o in placed if o["kind"] == "garage" and o["mass"] == wing["id"]), 2)
        b = build(bp)
        s, pairs, missing, extra = match3d(photo_fractions(self.OPENINGS), fractions(bp, b, "right"))
        self.assertEqual(missing, [])

    def test_unseen_windows_stay_and_upstairs_doors_become_windows(self):
        from blueprint.facade import place_openings_3d
        bp0 = self.bp()
        wing = bp0["masses"][1]["id"]
        before = [o for o in bp0["openings"] if o["mass"] == wing and o["side"] == "south" and o["kind"] == "window"]
        ops = [dict(self.OPENINGS[0]),                                            # a window on the main block only
               {"label": "door", "wall": "front", "along": 0.15, "up": 0.6, "w": 0.05, "h": 0.12, "up_wall": 0.75,
                "h_wall": 0.2, "w_m": 0.9, "h_m": 2.0, "into": 0.0}]               # a balcony's door upstairs
        bp, notes = place_openings_3d(bp0, ops, "right")
        after = [o for o in bp["openings"] if o["mass"] == wing and o["side"] == "south" and o["kind"] == "window"]
        self.assertEqual(len(after), len(before))          # the photo shows no window on the wing: it keeps its own
        main = bp["masses"][0]
        self.assertFalse([o for o in bp["openings"] if o["kind"] == "door" and o["mass"] == main["id"] and o["y"] > 1])
        self.assertEqual(notes["placed"]["door"], 0)

    def test_garage_doors_that_do_not_fit_lengthen_the_wall(self):
        from blueprint.facade import place_openings_3d
        bp, notes = place_openings_3d(self.bp(wing_d=5), self.OPENINGS, "right")
        wing = bp["masses"][1]
        self.assertTrue(notes["grown"])
        self.assertEqual(sum(1 for o in bp["openings"] if o["kind"] == "garage" and o["mass"] == wing["id"]), 2)
        load(bp)


class SeenOpenings(unittest.TestCase):
    """The photo's boxes put on the walls they cover, through the photo's camera."""

    def seen(self, openings, cam, roof="flat", **mass):
        from blueprint.camera import picture
        from blueprint.score import build_facts
        bp = house()
        bp["masses"][0].update(roof={"type": roof, "ridge": "z"}, **mass)
        bp["features"] = []
        empty = dict(bp, openings=[])
        bp["openings"] = openings
        pic = picture(build(bp), cam, 400)
        found = build_facts(pic["rgba"], pic["labels"])["openings"]
        return empty, [{"label": k, "box": b} for k, bs in found.items() for b in bs]

    def test_boxes_land_on_the_wall_they_cover(self):
        from blueprint.facade import place_openings
        cam = {"yaw": -40.0, "eye": 0.15, "dist": 2.0, "tilt": 0.5}
        want = [{"mass": "main", "side": s, "kind": "window", "u": 3, "y": 1, "w": 2, "h": 3, "frame": False, "sill": False}
                for s in ("south", "east")]
        bp, boxes = self.seen(want, cam)
        self.assertEqual(len(boxes), 2)
        got, _ = place_openings(bp, boxes, cam, "right")
        self.assertEqual({o["side"] for o in got["openings"]}, {"south", "east"})
        for o in got["openings"]:
            self.assertLessEqual(abs(o["u"] - 3), 1, o)
            self.assertLessEqual(abs(o["w"] - 2), 1, o)
        load(got)

    def test_a_window_in_a_gable_stays_in_it(self):
        from blueprint.build import LABELS
        from blueprint.facade import place_openings
        cam = {"yaw": 0.0, "eye": 0.2, "dist": 2.5, "tilt": 0.0}
        bp, _ = self.seen([], cam, "gable")
        m = load(bp)["masses"][0]
        got, notes = place_openings(bp, [{"label": "window", "box": [0.46, 0.3, 0.54, 0.42]}], cam)
        self.assertEqual(len(got["openings"]), 1, notes)
        self.assertGreaterEqual(got["openings"][0]["y"], m.get("walls") or m["storeys"] * m["storey_h"])
        self.assertTrue((build(got)["labels"] == LABELS.index("window")).any())


class PartEdits(unittest.TestCase):
    """The loop's corrections of one part."""

    def state(self):
        from blueprint.edits import initial
        return initial({"style": "suburban", "kind": "house", "form": {"parts": [
            {"part": "main", "storeys": 2, "roof": "gable", "front": {"door": True}},
            {"part": "wing", "storeys": 1, "roof": "gable", "side_garage_doors": 1}]}})

    def test_each_correction_moves_its_part(self):
        from blueprint.compose import compose
        from blueprint.edits import apply
        s0 = self.state()
        base = compose(s0["form"], s0["style"], s0["kind"], adjust=s0["adjust"])["masses"][1]
        for edit, check in (({"op": "part_height", "part": 1, "factor": 1.5}, lambda m: m["walls"] > base["walls"]),
                            ({"op": "part_depth", "part": 1, "factor": 1.5}, lambda m: m["d"] > base["d"]),
                            ({"op": "part_level", "part": 1, "delta": -2}, lambda m: m["y"] == base["y"] - 2),
                            ({"op": "part_forward", "part": 1, "delta": 2},
                             lambda m: m["z"] + m["d"] == base["z"] + base["d"] + 2)):
            s, note = apply(s0, edit)
            self.assertIsNone(note, edit)
            m = compose(s["form"], s["style"], s["kind"], adjust=s["adjust"])["masses"][1]
            self.assertTrue(check(m), edit)
        s, _ = apply(s0, {"op": "garage_doors", "part": 1, "value": 2})
        bp = compose(s["form"], s["style"], s["kind"], adjust=s["adjust"])
        self.assertEqual(sum(1 for o in bp["openings"] if o["kind"] == "garage"), 2)

    def test_conflicts_become_edits(self):
        from blueprint.compose import compose
        from blueprint.edits import apply, from_conflicts
        s0 = self.state()
        s0["form"]["parts"][1]["windows_across"] = 12                            # more than its wall holds
        bp = compose(s0["form"], s0["style"], s0["kind"])
        edits = from_conflicts(bp["meta"]["conflicts"], s0, bp)
        widen = [e for e in edits if e["op"] == "share" and e["part"] == 1]
        self.assertTrue(widen and widen[0]["factor"] > 1 and widen[0]["why"] == "conflict")
        s1, _ = apply(s0, widen[0])
        self.assertGreater(compose(s1["form"], s1["style"], s1["kind"])["masses"][1]["w"], bp["masses"][1]["w"])


class Check(unittest.TestCase):
    """The photo-only check: its answers against the build become corrections."""

    def setup(self):
        from blueprint.compose import compose
        from blueprint.edits import check_parts, initial
        state = initial({"style": "suburban", "kind": "house", "form": {"parts": [
            {"part": "main", "share": 50, "storeys": 2, "roof": "gable", "ridge": "perpendicular", "front": {"door": True}},
            {"part": "wing", "share": 50, "storeys": 1, "roof": "hip"}]}})
        bp = compose(state["form"], state["style"], state["kind"])
        descs, numbers = check_parts(bp, state)
        return state, bp, descs, numbers

    def test_answers_that_differ_become_edits(self):
        from blueprint.edits import from_check
        state, bp, descs, numbers = self.setup()
        self.assertEqual(descs, ["the main block", "a wing"])
        check = {"parts": [{"part": 1, "roof_ends": "triangle", "ridge": "along_front", "floor": "same", "storeys": 2,
                            "garage_doors": 0},
                           {"part": 2, "roof_ends": "triangle", "ridge": "along_front", "floor": "lower", "storeys": 2,
                            "garage_doors": 2, "garage_wall": "end"}], "tallest": 1}
        got = {(e["op"], e.get("part"), e.get("value")) for e in from_check(check, state, bp, numbers)}
        for want in (("ridge", 0, None), ("roof", 1, "gable"), ("part_level", 1, None), ("storeys", 1, None),
                     ("garage_doors", 1, 2)):
            self.assertIn(want, got)
        self.assertNotIn(("ridge", 1, None), got)          # the hip wing's ridge already runs left to right
        self.assertTrue(all(e["why"] == "check" for e in from_check(check, state, bp, numbers)))

    def test_the_check_keeps_what_both_askings_agree_on(self):
        import json as _json

        from blueprint import vision
        answers = iter([_json.dumps({"parts": [{"part": 1, "ridge": "along_front", "storeys": 2, "roof_ends": "slope"}],
                                     "tallest": 1}),
                        _json.dumps({"parts": [{"part": 1, "ridge": "along_front", "storeys": 3, "roof_ends": "slope"}],
                                     "tallest": 1})])
        saved = vision.ask
        vision.ask = lambda *a, **k: next(answers)
        try:
            got = vision.check((None, None), None, ["the main block"])
        finally:
            vision.ask = saved
        self.assertEqual(got["parts"], [{"part": 1, "ridge": "along_front", "roof_ends": "slope"}])
        self.assertEqual(got["disagreed"], 1)
        self.assertEqual(got["tallest"], 1)
        self.assertIn("front_to_back|along_front", vision._flipped(vision.CHECK))

    def test_only_answers_the_form_agrees_with_are_acted_on(self):
        from blueprint.edits import agreed_with_form
        state, bp, descs, numbers = self.setup()
        check = {"parts": [{"part": 1, "ridge": "along_front", "roof_ends": "triangle", "storeys": 2},
                           {"part": 2, "roof_ends": "slope", "storeys": 3}]}
        got = agreed_with_form(check, state["form"], numbers)["parts"]
        # the form read the main block's ridge perpendicular (front to back) and its wing hip with 1 storey
        self.assertEqual(got[0], {"part": 1, "roof_ends": "triangle", "storeys": 2})
        self.assertEqual(got[1], {"part": 2, "roof_ends": "slope"})

    def test_doors_size_a_level_they_agree_with(self):
        from blueprint.edits import from_check
        from blueprint.facade import levels
        state, bp, descs, numbers = self.setup()
        openings = [{"label": "door", "wall": "front", "along": 0.25, "up": 0.3, "w": 0.05, "h": 0.2, "w_m": 1, "h_m": 2.1},
                    {"label": "garage_door", "wall": "right", "along": 0.5, "along_wall": 0.5, "up": 0.08, "h": 0.2,
                     "w": 0.2, "w_wall": 0.4}]
        door_levels = levels(bp, openings)
        wing = bp["masses"][1]["id"]
        self.assertLessEqual(door_levels.get(wing, 0), -3)  # its garage door stands well below the entrance
        check = {"parts": [{"part": 2, "floor": "lower"}]}
        e = [e for e in from_check(check, state, bp, numbers, door_levels) if e["op"] == "part_level"][0]
        self.assertTrue(e["doors_agree"])
        self.assertEqual(e["delta"], door_levels[wing])


class RoofPass(unittest.TestCase):
    """Roofs as the photo shows them: the concrete questions' answers, and the parts they build."""

    def form(self, **seen):
        return {"parts": [{"part": "main", "width_m": 14, "depth_m": 9, "storeys": 2, "eave_m": 6, "roof": "gable",
                           "ridge": "perpendicular", "pitch_deg": 30, "front": {"door": True}, "roof_seen": seen}]}

    def compose(self, form, style="suburban", kind="house"):
        from blueprint.compose import compose
        bp = compose(form, style, kind)
        load(bp)
        b = build(bp)
        self.assertEqual(b["warnings"], [])
        return bp

    def test_three_quarter_pitch_climbs_stairs_and_slabs(self):
        b = build(house(pitch=0.75))
        shapes = [cell(b, 4, y, z)[0] for z, y in ((7, 4), (6, 5), (5, 5))]
        self.assertEqual(shapes[0][:6], "stairs")                 # the eave: a full step
        self.assertEqual(shapes[1], "slab_bottom")                # then half a step
        self.assertEqual(top(b), 7)

    def test_the_front_top_sets_the_ridge_and_the_pitch_class_the_slope(self):
        bp = self.compose(self.form(front_top="eave", pitch="medium"))
        self.assertEqual((bp["masses"][0]["roof"]["ridge"], bp["masses"][0]["roof"]["pitch"]), ("x", 0.75))
        bp = self.compose(self.form(front_top="triangle", pitch="low"))
        self.assertEqual((bp["masses"][0]["roof"]["ridge"], bp["masses"][0]["roof"]["pitch"]), ("z", 0.5))
        bp = self.compose(self.form(front_top="flat"))
        self.assertEqual(bp["masses"][0]["roof"]["type"], "flat")
        f = self.form(front_top="eave", pitch="medium")
        f["parts"][0]["pitch_deg"] = 50                          # the form's steep kept where the pass said medium
        self.assertEqual(self.compose(f)["masses"][0]["roof"]["pitch"], 1.0)
        for deg, seen, want in ((45, "medium", 1.0), (60, "steep", 2.0), (30, "steep", 2.0)):
            f = self.form(front_top="eave", pitch=seen)          # a steep style: the form's degrees first
            f["parts"][0]["pitch_deg"] = deg
            self.assertEqual(self.compose(f, "victorian")["masses"][0]["roof"]["pitch"], want, deg)

    def test_a_gable_rising_from_the_eave_is_its_own_mass(self):
        bp = self.compose(self.form(front_top="both", cross_at="left", pitch="medium"))
        main, xg = bp["masses"][0], bp["masses"][1]
        self.assertEqual(xg["id"], "x0")
        self.assertEqual((xg["roof"]["type"], xg["roof"]["ridge"]), ("gable", "z"))
        self.assertEqual(xg["z"] + xg["d"], main["z"] + main["d"] + 1)          # a block proud of the front
        self.assertLess(xg["x"] - main["x"], main["w"] // 3)                     # at the left
        self.assertTrue(any(o["mass"] == "x0" and o["kind"] == "window" for o in bp["openings"]))

    def test_tower_tops(self):
        for answer, roof, lantern in (("spire", "spire", False), ("lantern", "flat", True),
                                      ("battlements", "flat", False), ("cone", "pyramid", False)):
            form = {"parts": [{"part": "main", "storeys": 2, "roof": "gable"},
                              {"part": "tower", "storeys": 5, "roof": "flat", "roof_seen": {"tower_top": answer}}]}
            bp = self.compose(form, "gothic", "church")
            tower = bp["masses"][1]
            self.assertEqual(tower["roof"]["type"], roof, answer)
            self.assertEqual(any(f["kind"] == "lantern" and f["mass"] == tower["id"] for f in bp["features"]), lantern)
            if answer == "battlements":
                self.assertTrue(tower["roof"]["battlements"])

    def test_a_lighthouse_lantern_crowns_its_tower_not_the_house(self):
        for seen in ({"tower_top": "lantern"}, {}):
            form = {"parts": [{"part": "tower", "storeys": 4, "roof": "flat", "roof_seen": seen},
                              {"part": "main", "storeys": 1, "roof": "gable", "pitch_deg": 40}]}
            bp = self.compose(form, "victorian", "lighthouse")
            tower, house = bp["masses"][0], bp["masses"][1]
            self.assertEqual(house["roof"]["type"], "gable")
            self.assertEqual([f["mass"] for f in bp["features"] if f["kind"] in ("lantern", "gallery")],
                             [tower["id"], tower["id"]])

    def test_open_lantern_has_posts_and_a_cap(self):
        bp = {"masses": [{"id": "t", "x": 0, "z": 0, "w": 7, "d": 7, "y": 0, "walls": 10, "floors": [0],
                          "roof": {"type": "flat", "overhang": 0}}],
              "features": [{"kind": "lantern", "mass": "t", "h": 4, "open": True, "cap": "spire"}]}
        b = build(bp)
        self.assertEqual(cell(b, 1, 13, 1)[0], "full")           # a corner post
        self.assertEqual(cell(b, 3, 12, 1)[0], "air")            # open between the posts
        self.assertGreater(top(b), 15)                           # the spire on top

    def test_the_roof_pass_asks_each_part_what_it_shows(self):
        from blueprint import refine, vision
        asked = []

        def fake(vlm, photo, which, key):
            asked.append((which, key))
            return {"front_top": "both", "ends": "slope", "pitch": "steep", "cross_at": "right",
                    "tower_top": "lantern"}[key]
        saved = vision.roof_question, vision.roof_yes
        vision.roof_question = fake
        vision.roof_yes = lambda vlm, photo, which, key: asked.append((which, key)) or True
        try:
            read = {"form": {"parts": [{"part": "main", "roof": "gable"}, {"part": "tower", "roof": "flat"}]}}
            out = refine.roof_pass(None, None, read)
        finally:
            vision.roof_question, vision.roof_yes = saved
        self.assertEqual(out[0], {"front_top": "both", "ends": "slope", "pitch": "steep", "cross_at": "right"})
        self.assertEqual(out[1], {"tower_top": "lantern"})
        self.assertEqual(read["form"]["parts"][1]["roof_seen"], {"tower_top": "lantern"})
        self.assertIn("its tower, the part at the right of the 2 parts it is made of", [w for w, _ in asked])
        self.assertNotIn("slope", [k for _, k in asked])         # no flat roof against a pitched one: no tie-break

    def test_a_disagreement_is_settled_by_a_yes_no_question(self):
        from blueprint import refine, vision
        saved = vision.roof_yes
        try:
            for seen, form, yes, key, want in (("eave", "flat", False, "slope", "flat"),
                                               ("eave", "flat", True, "slope", "eave"),
                                               ("flat", "triangle", True, "slope", "triangle"),
                                               ("eave", "flat", None, "slope", "eave"),       # askings differ
                                               ("both", "eave", False, None, "both"),          # no question
                                               ("eave", "triangle", True, None, "eave")):
                asked = []
                vision.roof_yes = lambda vlm, photo, which, k, yes=yes: asked.append(k) or yes
                self.assertEqual(refine.settle_front(None, None, "it", seen, form), want, (seen, form, yes))
                self.assertEqual(asked, [key] if key else [])
        finally:
            vision.roof_yes = saved


class Example(unittest.TestCase):
    def test_example_writes_a_schematic(self):
        b = build(EXAMPLE)
        self.assertEqual(b["warnings"], [])
        shape, material = b["shape"], b["material"]
        solid = shape != 0
        self.assertTrue(V.VALID[shape[solid], material[solid]].all())
        d = Path(tempfile.mkdtemp())
        try:
            info = write_schem(shape, material, d / "build.schem")
            self.assertEqual(info["dims"], list(shape.shape))
            self.assertEqual(info["blocks"], int(solid.sum()) + 1)              # + the door's upper half
        finally:
            shutil.rmtree(d)


class Arbiter(unittest.TestCase):
    """Where two readings of a photo disagree (`arbiter`)."""

    @staticmethod
    def block(x0, x1, roof, kind="wing"):
        return {"block": kind, "roof": roof, "storeys": 2, "wall": [x0, 0.4, x1, 0.9], "top": [x0, 0.2, x1, 0.4], "span": [x0, x1]}

    @staticmethod
    def read(*fronts, **features):
        return {"form": {"parts": [{"part": "main" if k == 0 else "wing", "roof": "gable", "ridge": "parallel", "eave_m": 5, "width_m": 8,
                                    "roof_seen": {"front_top": f}} for k, f in enumerate(fronts)]}, "looks": {"features": features}}

    def test_verdict(self):
        from blueprint.arbiter import verdict
        self.assertEqual(verdict(["x", "x", "z", "x"]), "x")
        self.assertIsNone(verdict(["x", "z", "z", "x"]))
        self.assertIsNone(verdict(["porch", "roof"]))
        self.assertIsNone(verdict([None, None, None, "x"]))

    def test_side_wall_is_no_section(self):
        from blueprint.arbiter import apply, suspect
        blocks = [self.block(0.1, 0.4, "slope to the camera", "main"), self.block(0.4, 0.7, "slope to the camera"),
                  self.block(0.7, 0.8, "gable end to the camera", "garage")]
        self.assertEqual(suspect(blocks, "right"), 2)
        self.assertIsNone(suspect(blocks, "left"))                          # as wide as its neighbour: a section
        self.assertIsNone(suspect(blocks, "none"))
        read = self.read("eave", "triangle")
        now = apply({"side": {"block": 2, "is": "side"}, "ways": [{"block": 1, "part": 1, "is": "x"}], "porches": []}, read, blocks, [], [])
        self.assertEqual(len(now["blocks"]), 2)
        self.assertEqual(now["read"]["form"]["parts"][1]["roof_seen"]["front_top"], "eave")
        self.assertEqual(read["form"]["parts"][1]["roof_seen"]["front_top"], "triangle")      # the reading itself is kept
        # read as a part too: gone from both
        now = apply({"side": {"block": 1, "is": "side"}}, self.read("eave", "triangle"), blocks[:2], [], [])
        self.assertEqual((len(now["blocks"]), len(now["read"]["form"]["parts"])), (1, 1))
        read = dict(self.read("eave", "triangle"), roofs=[1, 2])
        read["looks"]["parts"] = ["a", "b"]
        now = apply({"side": {"block": 1, "is": "side"}}, read, blocks[:2], [], [])
        self.assertEqual((now["read"]["roofs"], now["read"]["looks"]["parts"]), ([1], ["a"]))

    def test_porches(self):
        from blueprint.arbiter import apply, disputed_porches
        none = dict(porch=False, veranda=False, portico=False)
        roof = {"kind": "porch_roof", "box": [0.2, 0.5, 0.6, 0.55]}
        asked = disputed_porches({}, self.read("eave", **none), [], [roof])
        self.assertEqual(asked[0]["box"], [0.2, 0.5, 0.6, 1.0])                # with the open space under it
        for says, boxes, items in ((True, 1, 1), (False, 0, 0), (None, None, 1)):
            now = apply({"porches": [dict(asked[0], **{"is": says})]}, self.read("eave", **none), [], [], [roof])
            self.assertEqual(now["porch_boxes"] if boxes is None else len(now["porch_boxes"]), boxes)
            self.assertEqual(len(now["items"]), items)
        porch = {"what": "porch", "box": [0.2, 0.5, 0.6, 0.95]}
        self.assertEqual(disputed_porches({}, self.read("eave", porch=True), [porch], [roof]), [])      # two agree
        asked = disputed_porches({}, self.read("eave", **none), [porch], [])
        now = apply({"porches": [dict(asked[0], **{"is": False})]}, self.read("eave", **none), [], [porch], [])
        self.assertEqual((now["porches"], now["porch_boxes"]), ([], []))

    def test_nothing_settled_changes_nothing(self):
        from blueprint.arbiter import apply
        read, blocks = self.read("eave"), [self.block(0.1, 0.9, "gable end to the camera", "main")]
        now = apply(None, read, blocks, [], [])
        self.assertEqual((now["read"], now["blocks"]), (read, blocks))


class TimberFrame(unittest.TestCase):
    def beams(self, **mass):
        bp = house()
        bp["masses"][0].update(decor=["half_timber"], **mass)
        bp["materials"] = {"wall": "white_terracotta", "trim": "dark_oak_planks"}
        b = build(bp)
        return lambda x, y, z=6: cell(b, x, y, z)[1] == "dark_oak_planks"

    def test_a_house_of_one_storey_has_its_beams(self):
        at = self.beams()
        self.assertTrue(all(at(x, y) for x in (0, 3, 6) for y in range(5)))              # posts
        self.assertTrue(all(at(x, y) for x in range(9) for y in (0, 4)))                 # sill and head beam
        self.assertFalse(any(at(x, y) for x in (1, 2, 4, 5) for y in (1, 2, 3)))

    def test_a_ground_floor_of_another_material_has_none(self):
        at = self.beams(storeys=2, lower_wall={"rows": 5, "block": "bricks"})
        self.assertFalse(any(at(x, y) for x in range(9) for y in range(5)))
        self.assertTrue(all(at(x, y) for x in (0, 3, 6) for y in range(5, 10)))

    def test_the_posts_go_on_up_the_gables(self):
        at = self.beams()
        self.assertTrue(at(8, 6, 3))
        self.assertFalse(at(8, 6, 2))

    def test_a_high_wall_has_a_beam_a_storey(self):
        from blueprint.parts import _rails
        self.assertEqual(sorted(_rails([0, 17], 6)), [0, 6, 11, 17])
        self.assertEqual(sorted(_rails([0, 5, 9], 5)), [0, 5, 9])


class NotThere(unittest.TestCase):
    """Parts of the form the photo's building does not have: only where the check and the outlines agree."""
    form = {"parts": [{"part": "main", "share": 40, "storeys": 25}, {"part": "tower", "share": 20, "storeys": 45},
                      {"part": "wing", "share": 40, "storeys": 25}]}

    def gone(self, said, blocks, form=None):
        from blueprint.refine import absent
        return absent({"parts": [{"part": k + 1, "exists": v} for k, v in enumerate(said)]}, form or self.form, {1: 0, 2: 1, 3: 2}, [{}] * blocks)

    def test_both_have_to_say_so(self):
        self.assertEqual(self.gone([True, False, False], 1), [1, 2])
        self.assertEqual(self.gone([True, False, False], 3), [])              # as many outlined as read
        self.assertEqual(self.gone([True, True, True], 1), [])                # the check sees them all
        self.assertEqual(self.gone([True, False, False], 0), [])              # nothing outlined

    def test_no_more_than_there_are_too_many_the_smallest_first_and_never_the_main_one(self):
        self.assertEqual(self.gone([True, False, False], 2), [1])
        self.assertEqual(self.gone([False, False, False], 1), [1, 2])
        self.assertEqual(self.gone([True, False, False], 1, dict(self.form, units=3)), [])      # a row's houses

    def test_a_part_left_out_is_out_of_every_list(self):
        from blueprint.arbiter import drop_parts
        read = {"form": {"parts": [{"part": "main"}, {"part": "tower"}, {"part": "wing"}]}, "roofs": [1, 2, 3],
                "looks": {"parts": ["a", "b", "c"], "features": {}}}
        drop_parts(read, [1])
        self.assertEqual([p["part"] for p in read["form"]["parts"]], ["main", "wing"])
        self.assertEqual((read["roofs"], read["looks"]["parts"]), ([1, 3], ["a", "c"]))

def facade(storeys, across, high=600, wide=240, pier=(200, 190, 170), glass=(40, 50, 60)):
    """A photo of nothing but a wall: `storeys` rows of `across` dark windows on it."""
    rgb = np.zeros((high, wide, 3), np.uint8) + np.array(pier, np.uint8)
    y, x = np.arange(high) * storeys / high % 1, np.arange(wide) * across / wide % 1
    rgb[np.outer((y > 0.3) & (y < 0.8), (x > 0.25) & (x < 0.75))] = glass
    return rgb


class TallBuildings(unittest.TestCase):
    """Heights, windows and plans of buildings too big to outline window by window."""

    def test_windows_that_repeat_are_counted(self):
        from blueprint import grid
        got = grid.read(facade(20, 10), [0, 0, 1, 1])
        self.assertAlmostEqual(got["storeys"], 20, delta=0.5)
        self.assertAlmostEqual(got["across"], 10, delta=0.6)
        self.assertLess(max(got["dark"]), 80)
        self.assertGreater(min(got["light"]), 150)
        self.assertIsNone(grid.read(np.full((600, 240, 3), 128, np.uint8), [0, 0, 1, 1]))         # nothing repeats

    def test_boards_and_bricks_are_not_storeys(self):
        from blueprint import grid
        self.assertTrue(grid.believed({"storeys": 38.0}, (30, 25)))
        self.assertFalse(grid.believed({"storeys": 60.0}, (2, 2)))
        self.assertFalse(grid.believed({"storeys": 200.0}, (12, 10)))
        self.assertFalse(grid.believed(None, (30, 25)))

    def test_a_count_replaces_what_was_guessed(self):
        from blueprint import grid
        read = {"form": {"parts": [{"part": "main", "storeys": 12, "width_m": 20, "eave_m": 36.0, "roof": "flat"}]}}
        blocks = [{"block": "main", "wall": [0, 0, 1, 1], "top": None, "roof": "flat", "span": [0, 1], "storeys": 12}]
        grid.count(read, blocks, facade(20, 10), np.ones((600, 240), bool))
        p = read["form"]["parts"][0]
        self.assertEqual((p["storeys"], blocks[0]["storeys"], p["windows_across"]), (20, 20, 10))
        self.assertAlmostEqual(p["eave_m"], 60.0, delta=0.1)
        self.assertEqual(grid.masses(read["form"])[:2], ("p0", "tier1"))
        colours = {"wall": (30.0, 0.0, 0.0), "parts": {}}
        grid.own_colours(colours, [p])
        self.assertGreater(colours["wall"][0], 65)                          # its piers', not the mean with its windows

    def test_a_towers_steps_lean_and_point_come_from_its_outline(self):
        from blueprint import grid
        walls = [{"wall": [0.25, 0.0, 0.75, 1.0]}]
        stepped, leaning, pointed = (np.zeros((400, 200), bool) for _ in range(3))
        stepped[200:, 50:150] = stepped[:200, 75:125] = True
        for y in range(400):
            half = 25 + 25 * y / 400
            leaning[y, int(100 - half):int(100 + half)] = True
        pointed[100:, 50:150] = pointed[:100, 95:105] = True
        got = grid.profile(stepped, walls, 0.05, False, True)
        self.assertEqual([t[0] for t in got["tiers"]], [10, 10])
        self.assertAlmostEqual(got["tiers"][1][1], 0.5, delta=0.05)
        self.assertAlmostEqual(grid.profile(leaning, walls, 0.05, False, False, True)["taper"], 0.55, delta=0.08)
        self.assertEqual(grid.profile(pointed, walls, 0.05, True, False)["crown"]["storeys"], 5)
        self.assertIsNone(grid.profile(pointed, walls, 0.05, False, False)["crown"])            # only where the reading has one

    def test_how_slender_a_building_is(self):
        from blueprint.segment import slender
        mask = np.zeros((400, 200), bool)
        mask[20:380, 60:140] = True
        self.assertAlmostEqual(slender(mask), 4.5, delta=0.1)
        mask[360:380, 20:180] = True                                        # low things at its foot
        self.assertAlmostEqual(slender(mask), 4.5, delta=0.1)
        mask[20:380, :140] = True
        self.assertEqual(slender(mask), 0.0)                                # it runs out of the photo

    def test_neighbours_further_away_are_cut_out(self):
        from blueprint.segment import by_distance
        dist, mask = np.full((200, 200), 50.0), np.zeros((200, 200), bool)
        mask[20:180, 40:120] = mask[60:180, 121:180] = True
        dist[20:180, 40:120], dist[60:180, 121:180] = 10.0, 25.0
        blocks = [{"wall": [0.2, 0.1, 0.6, 0.9], "top": None}]
        new, other, _ = by_distance(mask, mask, dist, np.ones_like(mask), blocks)
        self.assertGreater(new[30:170, 45:115].mean(), 0.95)
        self.assertLess(new[70:170, 130:170].mean(), 0.05)
        self.assertEqual(list(other), [])
        dist[60:180, 121:180] = 10.5                                        # its own wing, hardly further
        self.assertGreater(by_distance(mask, mask, dist, np.ones_like(mask), blocks)[0][70:170, 130:170].mean(), 0.95)

    def test_two_buildings_one_behind_the_other(self):
        from blueprint import arbiter
        from blueprint.segment import by_distance
        dist, mask = np.full((200, 200), 90.0), np.zeros((200, 200), bool)
        mask[10:110, 60:160] = mask[110:190, 20:130] = True
        dist[10:110, 60:160], dist[110:190, 20:130] = 60.0, 20.0
        blocks = [{"block": "tower", "wall": [0.3, 0.05, 0.8, 0.55], "top": None, "roof": "flat", "span": [0.3, 0.8], "storeys": 30},
                  {"block": "main", "wall": [0.1, 0.55, 0.65, 0.95], "top": None, "roof": "flat", "span": [0.1, 0.65], "storeys": 3}]
        new, other, _ = by_distance(mask, mask, dist, np.ones_like(mask), blocks)
        self.assertEqual(list(other), [1])
        self.assertLess(new[120:185, 25:125].mean(), 0.05)
        read = {"form": {"parts": [{"part": "tower", "storeys": 30, "share": 50}, {"part": "main", "storeys": 3, "share": 50}]}}
        now = arbiter.apply({}, read, blocks, [], [], [{}, {"other": True}])
        self.assertEqual([b["block"] for b in now["blocks"]], ["tower"])
        self.assertEqual([p["part"] for p in now["read"]["form"]["parts"] if p.get("storeys") == 3], [])

    def test_settled_boxes_follow_the_new_frame(self):
        from blueprint.arbiter import reframed
        settled = {"rooftop": [{"box": [0.5, 0.5, 1.0, 1.0]}]}
        got = reframed(settled, {"frame_first": [0, 0, 200, 200], "frame": [100, 100, 200, 200]})
        self.assertEqual(got["rooftop"][0]["box"], [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(settled["rooftop"][0]["box"], [0.5, 0.5, 1.0, 1.0])
        self.assertIs(reframed(settled, {"frame": [0, 0, 1, 1]}), settled)

    def test_a_tower_is_built_as_slender_as_the_photo_has_it(self):
        from blueprint.compose import compose
        measured = {"width_m": 30.0, "depth_m": 30.0, "height_m": 30.0}
        for storeys, slender in ((14, 4.0), (8, 2.0), (14, 0.0)):
            bp = compose({"parts": [{"part": "main", "storeys": storeys, "width_m": 30, "eave_m": 30, "roof": "flat"}]}, "modern", "skyscraper",
                         dict(measured, slender=slender))
            m = bp["masses"][0]
            if slender:
                self.assertAlmostEqual(m["walls"] / m["w"], slender, delta=0.15 * slender)
            self.assertAlmostEqual(m["w"], m["d"], delta=2)                 # its depth goes with its width
            build(load(bp))

    def test_a_counted_wall_has_its_windows(self):
        from blueprint.compose import compose
        form = {"parts": [{"part": "main", "storeys": 30, "width_m": 30, "eave_m": 100, "roof": "flat", "counted": True, "windows_across": 9, "window_style": "rect",
                           "glass": [40, 50, 60]}]}
        bp = compose(form, "modern", "skyscraper", {"width_m": 30.0, "depth_m": 30.0, "height_m": 100.0, "slender": 3.0})
        windows = [o for o in bp["openings"] if o["kind"] == "window" and o["side"] == "south"]
        self.assertGreater(len({o["y"] for o in windows}), 25)
        self.assertEqual(len({o["u"] for o in windows}), 9)
        self.assertIn(bp["masses"][0].get("materials", {}).get("window", bp["materials"]["window"]), ("gray_stained_glass", "black_stained_glass"))
        build(load(bp))

    def test_a_towers_shape_is_built_from_its_outline(self):
        from blueprint.compose import compose
        form = {"parts": [{"part": "main", "storeys": 20, "width_m": 24, "eave_m": 60, "roof": "flat", "counted": True, "windows_across": 8}],
                "profile": {"tiers": [[12, 1.0], [8, 0.6]], "taper": None, "crown": {"storeys": 6, "wide": 0.3}}}
        measure = {"width_m": 24.0, "depth_m": 24.0, "height_m": 80.0, "slender": 3.0}
        bp = compose(form, "art_deco", "skyscraper", measure)
        by = {m["id"]: m for m in bp["masses"]}
        self.assertAlmostEqual(by["tier1"]["w"] / by["p0"]["w"], 0.6, delta=0.12)
        self.assertIn("spire", by)
        self.assertTrue([o for o in bp["openings"] if o["mass"] == "tier1"])                   # its steps have windows too
        build(load(bp))
        lean = compose(dict(form, profile={"tiers": [[20, 1.0]], "taper": 0.5, "crown": None}), "modern", "skyscraper", measure)
        m = lean["masses"][0]
        self.assertAlmostEqual((m["w"] - 2 * m["taper"]) / m["w"], 0.5, delta=0.12)

    def test_a_mast_is_no_spire_and_a_glass_screen_no_lantern(self):
        from blueprint.compose import compose
        parts = [{"part": "tower", "storeys": 20, "width_m": 12, "eave_m": 60, "roof": "flat", "roof_seen": {"tower_top": "spire"}},
                 {"part": "main", "storeys": 10, "width_m": 24, "eave_m": 30, "roof": "flat"}]
        bp = compose({"parts": parts, "crown": "antenna"}, "modern", "skyscraper", None)
        tower = next(m for m in bp["masses"] if m["id"] == "p0")
        self.assertEqual(tower["roof"]["type"], "flat")
        mast = next(f for f in bp["features"] if f["kind"] == "stack")
        self.assertTrue(tower["x"] <= mast["x"] < tower["x"] + tower["w"] and mast["y"] >= tower["y"] + tower["walls"])
        self.assertEqual(next(m for m in compose({"parts": parts}, "modern", "skyscraper", None)["masses"] if m["id"] == "p0")["roof"]["type"], "spire")
        parts[0]["roof_seen"] = {"tower_top": "lantern"}
        kinds = lambda kind: [f["kind"] for f in compose({"parts": parts}, "modern", kind, None)["features"]]      # noqa: E731
        self.assertNotIn("lantern", kinds("office"))
        self.assertIn("lantern", kinds("church"))

    def test_a_wedge(self):
        bp = {"masses": [{"id": "m", "x": 0, "z": 0, "w": 15, "d": 25, "y": 0, "storeys": 2, "storey_h": 5, "shape": "wedge", "prow": 3,
                          "corner_trim": False, "roof": {"type": "flat"}}]}
        b = build(load(bp))
        wide = lambda z: [x for x in range(15) if cell(b, x, 3, z)[0] != "air"]      # noqa: E731
        self.assertEqual((min(wide(0)), max(wide(0))), (0, 14))
        self.assertEqual(max(wide(24)) - min(wide(24)), 2)
        with self.assertRaises(BlueprintError):
            load({"masses": [dict(bp["masses"][0], roof={"type": "gable"})]})
        with self.assertRaises(BlueprintError):
            load({"masses": [dict(bp["masses"][0], prow=40)]})

    def test_a_building_said_to_be_a_wedge_is_built_as_one(self):
        from blueprint import arbiter
        from blueprint.compose import compose
        read = {"form": {"parts": [{"part": "main", "storeys": 12, "width_m": 14, "depth_m": 30, "eave_m": 40, "roof": "flat", "share": 100}]}}
        now = arbiter.apply({"plan": {"is": "wedge"}}, read, [], [], [])
        self.assertEqual(now["read"]["form"]["parts"][0]["shape"], "wedge")
        self.assertNotIn("shape", arbiter.apply({"plan": {"is": "box"}}, read, [], [], [])["read"]["form"]["parts"][0])
        bp = compose(now["read"]["form"], "classical", "skyscraper", None)
        m = bp["masses"][0]
        self.assertEqual(m["shape"], "wedge")
        self.assertGreater(m["d"], m["w"])
        self.assertGreater(len([o for o in bp["openings"] if o["side"] == "west"]), 20)
        self.assertEqual(len([o for o in bp["openings"] if o["side"] == "west"]), len([o for o in bp["openings"] if o["side"] == "east"]))
        build(load(bp))

    def test_which_buildings_are_asked_for_their_plan(self):
        from blueprint.arbiter import may_be_wedge
        self.assertTrue(may_be_wedge([{"storeys": 20, "roof": "flat", "width_m": 14}]))
        self.assertFalse(may_be_wedge([{"storeys": 2, "roof": "flat", "width_m": 14}]))
        self.assertFalse(may_be_wedge([{"storeys": 5, "roof": "gable", "width_m": 14}]))
        self.assertFalse(may_be_wedge([{"storeys": 20, "roof": "flat", "width_m": 14, "shape": "round"}]))
        self.assertFalse(may_be_wedge([]))

    def test_a_stretch_of_a_counted_wall_is_not_painted(self):
        from blueprint import front
        from blueprint.compose import compose
        bp = load(compose({"parts": [{"part": "main", "storeys": 8, "width_m": 20, "roof": "flat"}], "wall": {"material": "concrete", "colour": "white"}}))
        items = [{"kind": "wall", "box": [0, 0, 1, 1], "material": "concrete", "colour": "white", "part": "main", "lab": [90, 0, 0]},
                 {"kind": "wall", "box": [0.3, 0.1, 0.6, 0.9], "material": "brick", "colour": "red", "part": "main", "lab": [40, 40, 25]}]
        cam = {"yaw": 0.0, "eye": 0.5, "dist": 6.0, "tilt": 0.0}
        panels = lambda **kw: [o for o in front.draw_on(bp, items, cam, **kw)[0]["openings"] if o["kind"] == "panel"]      # noqa: E731
        self.assertTrue(panels())
        self.assertFalse(panels(counted=("p0",)))


class Plan3D(unittest.TestCase):
    """A house built where the 3D measurement has its front walls (`plan3d`): a garage before the left block, the entrance set
    back between two others under a porch, the right block well forward."""

    FRONTS = [{"at": -17.4, "from": 3.3, "to": 9.0, "low": 0.4, "high": 2.4, "ahead": [{"at": -15.2, "from": 3.4, "to": 8.4, "low": -3.0, "high": -0.5}]},
              {"at": -15.7, "from": 9.5, "to": 11.1, "low": 0.0, "high": 2.5, "ahead": []},
              {"at": -11.2, "from": 12.9, "to": 16.4, "low": -1.1, "high": 2.5, "ahead": []}]
    BLOCKS = [{"block": k, "storeys": 2, "span": s, "wall": [s[0], 0.3, s[1], 0.7], "top": [s[0], 0.2, s[1], 0.3], "roof": r}
              for k, s, r in (("main", (0.1, 0.5), "hip"), ("wing", (0.5, 0.7), "hip"), ("wing", (0.7, 0.92), "gable end to the camera"))]
    FORM = {"parts": [{"part": "main", "width_m": 16, "depth_m": 12, "eave_m": 6, "storeys": 2, "roof": "hip", "front": {"garage_doors": 1}},
                      {"part": "wing", "width_m": 14, "depth_m": 12, "eave_m": 6, "storeys": 2, "roof": "hip", "front": {"door": True}}],
            "wall": {"material": "stucco", "colour": "white"}, "roof_colour": "brown"}

    def built(self):
        import copy
        from blueprint.compose import compose
        from blueprint.massing import outlined
        blocks = copy.deepcopy(self.BLOCKS)
        blocks[0]["ahead"] = [{"block": "garage", "wall": [0.2, 0.57, 0.5, 0.7], "top": [0.2, 0.48, 0.5, 0.55], "roof": "hip"}]
        form = outlined(self.FORM, blocks, 1.5, self.FRONTS, 13.8)
        return form, load(compose(form, "suburban", "house", {"width_m": 14, "depth_m": 13, "height_m": 6}))

    def test_a_block_goes_on_behind_the_one_farther_forward(self):
        from blueprint.plan3d import cuts, plan_of
        self.assertEqual(cuts(self.FRONTS), [3.3, 9.5, 12.9, 16.4])
        plan = plan_of(self.BLOCKS, self.FRONTS, 13.8)
        self.assertAlmostEqual(plan[2]["forward"] / plan[2]["wide"], 6.2 / 3.5, 1)
        self.assertGreater(plan[2]["deep"], plan[1]["deep"])
        flat = [dict(f, at=-15.0, ahead=[]) for f in self.FRONTS]
        self.assertIsNone(plan_of(self.BLOCKS, flat, 13.8))                 # one straight front: nothing to build from
        self.assertIsNone(plan_of(self.BLOCKS, [self.FRONTS[0], None, self.FRONTS[2]], 13.8))

    def test_the_garage_stands_before_the_house(self):
        form, bp = self.built()
        self.assertTrue(form["planned"])
        by = {m["id"]: m for m in bp["masses"]}
        front = lambda k: by[k]["z"] + by[k]["d"]      # noqa: E731
        self.assertEqual({o["mass"] for o in bp["openings"] if o["kind"] == "garage"}, {"p0ahead"})
        self.assertLess(by["p0ahead"]["walls"], by["p0"]["walls"] - 2)
        self.assertTrue(front("p0") < front("p0ahead") and front("p0") < front("p1") < front("p2"))
        build(bp)

    def test_windows_on_the_walls_they_were_measured_at(self):
        from blueprint.plan3d import openings
        _, bp = self.built()
        spot = lambda at, x, deep, wide, low=1.2, high=2.0: {"at": at, "x": x, "deep": deep, "wide": wide, "low": low, "high": high}      # noqa: E731
        spots = [spot(-17.5, 4.1, .07, .46), spot(-19.0, 2.9, .96, .09), spot(-16.7, 9.35, .31, .06), spot(-11.3, 14.2, .28, .65),
                 spot(-15.2, 5.9, .42, 3.7, -2.8, -1.2), spot(-33.7, 1.7, .5, .5), None]
        got = openings(bp, [{"label": "window", "spot": k} for k in range(7)], self.FRONTS, spots, "left")
        self.assertEqual([g and (g["mass"]["id"], g["side"]) for g in got],
                         [("p0", "south"), ("p0", "west"), ("p1", "west"), ("p2", "south"), ("p0ahead", "south"), None, None])
        self.assertLess(got[0]["t1"], got[0]["mass"]["w"] / 3)
        self.assertGreater(got[0]["j0"], got[0]["mass"]["walls"] / 2)       # upstairs

    def test_a_porch_under_a_gable_and_a_round_bay(self):
        from blueprint.plan3d import bay, porch
        _, bp = self.built()
        post = lambda x: {"kind": "post", "box": [0.6, 0.6, 0.65, 0.9], "spot": {"at": -10.6, "x": x, "deep": .5, "wide": .5, "low": -2.0, "high": -0.3}}      # noqa: E731
        gable = {"kind": "gable", "box": [0.6, 0.5, 0.8, 0.6], "spot": {"at": -10.6, "x": 11.3, "deep": 1, "wide": 4.1, "low": -0.3, "high": 1.0}}
        outline = {"what": "porch", "held": "pillars", "supports": 2, "rail": "none", "roofed": True, "box": [0.5, 0.45, 0.85, 0.95]}
        (_, f), = porch(bp, [outline], [post(9.9), post(12.5), gable], self.FRONTS)
        self.assertEqual((f["mass"], f["gable"]), ("p1", True))
        self.assertGreater(f["depth"], 8)
        self.assertEqual(porch(bp, [outline], [gable], self.FRONTS), [])    # no posts seen: not known how far it stands out
        spots = [{"at": a, "x": x, "deep": .3, "wide": .3, "low": 1.3, "high": 2.3} for a, x in ((-14.9, 11.3), (-14.1, 11.7), (-13.9, 12.4))]
        (ks, g), = bay(bp, [{"label": "window", "spot": k} for k in range(3)], spots, self.FRONTS)
        self.assertEqual((ks, g["mass"], g["round"]), ([0, 1, 2], "p1", True))
        bp["features"] = [f, g]
        b, m = build(load(bp)), next(m for m in bp["masses"] if m["id"] == "p1")
        z = m["z"] + m["d"] - 1 + f["depth"]
        self.assertNotEqual(cell(b, m["x"] + f["posts"][0], 2, z)[0], "air")                # a pillar
        self.assertEqual(cell(b, m["x"] + f["w"] // 2, 2, z)[0], "air")                     # and the way in beside it

    def test_the_camera_stands_where_it_was_measured(self):
        from blueprint.camera import from_fronts
        occ = np.ones((20, 10, 20), bool)
        got = from_fronts({"yaw": 5.0, "eye": 0.1, "dist": 1.0, "tilt": 0.5}, self.FRONTS, occ)
        self.assertGreater(got["yaw"], 20)                                  # the house is to its right
        self.assertGreater(got["dist"], 1.2)

    def test_brick_called_dark_brown_and_a_garage_door_like_its_wall(self):
        from blueprint.drawing import _colour
        from blueprint.facade import show_garages
        self.assertEqual(_colour("brick, dark brown, upper right section"), "dark brown")
        self.assertEqual(_colour("brick, left"), "brick")
        bp = {"materials": {"wall": "smooth_quartz", "garage": "smooth_quartz"}, "masses": [{"id": "a"}, {"id": "b"}],
              "openings": [{"kind": "garage", "mass": "a"}]}
        show_garages(bp)
        self.assertEqual([m.get("materials") for m in bp["masses"]], [{"garage": "pale_oak_planks"}, None])


class Grand(unittest.TestCase):
    """Temple fronts, great arcades and classical towers (`grand`, `monument`)."""

    @staticmethod
    def front(w=60, walls=36, pitch=0.5, **more):
        return {"masses": [{"id": "p0", "x": 0, "z": 0, "w": 40, "d": 24, "y": 0, "walls": more.get("wings", 22), "storey_h": 11, "roof": {"type": "flat"}},
                           {"id": "p1", "x": 40, "z": 0, "w": w, "d": 34, "y": 0, "walls": walls, "storey_h": 12,
                            "roof": {"type": "gable", "ridge": "z", "pitch": pitch, "overhang": 1}},
                           {"id": "p2", "x": 40 + w, "z": 0, "w": 40, "d": 24, "y": 0, "walls": more.get("wings", 22), "storey_h": 11, "roof": {"type": "flat"}}],
                "materials": {"wall": "calcite", "door": "spruce_planks"},
                "openings": [{"kind": "door", "mass": "p1", "side": "south", "u": 29, "y": 1, "w": 2, "h": 3}],
                "features": more.get("features", []), "meta": {"style": "neoclassical", "kind": "government", **more.get("meta", {})}}

    def test_a_temple_front(self):
        from blueprint import grand
        bp = load(self.front(features=[{"kind": "portico", "mass": "p1", "side": "south", "u": 0, "w": 60, "depth": 4, "columns": 8, "pediment": True}],
                             meta={"front_slope": 0.6}))
        got = load(grand.finish(bp, {"columns": 8, "triangle": "on the columns", "beside_steps": "seated figures"}, 0.25, (57, 0, -4)))
        f = next(f for f in got["features"] if f["kind"] == "portico")
        self.assertTrue(f["grand"] and f["columns"] == 8 and f["thick"] >= 3)
        self.assertEqual(got["materials"]["wall"], "smooth_quartz")         # white marble, in blue evening light
        self.assertAlmostEqual(next(m for m in got["masses"] if m["id"] == "p1")["roof"]["pitch"], 1 / 3)
        self.assertGreater(next(m for m in got["masses"] if m["id"] == "p1")["walls"], 36 + 9)      # raised, and its beam over the columns
        self.assertEqual(sum(f["kind"] == "statue" for f in got["features"]), 2)
        self.assertTrue(any(o["kind"] == "panel" and o["h"] >= 8 and o["material"] == "spruce_planks" for o in got["openings"]))
        b = build(got)
        row = b["shape"][40 - b["origin"][0]:100 - b["origin"][0], f["lift"] + 12 - b["origin"][1], 34 + f["depth"] - 2 - b["origin"][2]] > 0
        self.assertEqual(int((np.diff(row.astype(int)) == 1).sum() + row[0]), 8)            # eight columns, sky between them
        self.assertTrue((row == row[::-1]).all())

    def test_a_front_of_great_arches(self):
        from blueprint import grand
        seen = {"arches": 3, "between": "paired", "wall_above": True, "triangle": "behind the wall above", "figures_above": 5, "beside_steps": "lions",
                "wing_ground": "arched", "wing_upper": "rect", "wing_columns": True, "roof_railing": True}
        got = load(grand.finish(load(self.front(90, 60, wings=45, meta={"below": {"p0": 14, "p2": 14}})), seen, 0.2, (75, 1, 3)))
        arcade = next(f for f in got["features"] if f["kind"] == "arcade")
        self.assertEqual((arcade["arches"], arcade["columns"]), (3, "paired"))
        self.assertEqual(got["materials"]["wall"], "mushroom_stem")         # a warm white stone
        by = {m["id"]: m for m in got["masses"]}
        self.assertEqual(by["p1"]["walls"] - by["p0"]["walls"], 14)         # the wings as far under it as in the photo
        self.assertIn("attic", by)
        self.assertEqual(sum(f["kind"] == "statue" and f["figure"] == "standing" for f in got["features"]), 6)      # a pair over each pair of columns
        build(got)

    def test_small_or_unasked_buildings_stay_as_they_are(self):
        import copy
        from blueprint import grand
        bp = load(self.front())
        self.assertEqual(grand.finish(copy.deepcopy(bp), None), bp)
        small = load(house())
        self.assertEqual({k: v for k, v in grand.finish(copy.deepcopy(small), {"columns": 4}).items() if k in ("masses", "features")},
                         {k: small[k] for k in ("masses", "features")})

    def test_what_is_no_grand_front(self):
        from blueprint.grand import fronted, low
        self.assertTrue(fronted({"columns": 6}) and fronted({"arches": 3, "between": "paired"}))
        self.assertFalse(fronted({"columns": 2, "arches": 0}) or fronted({"arches": 2, "between": "none"}) or fronted(None))
        blocks = [{"block": "main", "wall": [0.2, 0.5, 0.6, 0.9]}, {"block": "tower", "wall": [0.5, 0.1, 0.6, 0.9]}]
        porch = lambda top: [{"what": "porch", "held": "columns", "box": [0.3, top, 0.6, 0.95]}]      # noqa: E731
        self.assertTrue(low(porch(0.75), blocks))                           # an entrance porch under two more storeys
        self.assertFalse(low(porch(0.45), blocks) or low([], blocks))

    def test_outlines_are_proportions_only_seen_straight_on(self):
        from blueprint.massing import outlined
        part = lambda role, w: {"part": role, "shape": "box", "width_m": w, "depth_m": 12, "storeys": 2, "eave_m": 8, "roof": "flat"}      # noqa: E731
        blocks = [{"block": k, "span": [a, b], "wall": [a, 0.4, b, 0.8], "top": None, "roof": "flat", "storeys": 2}
                  for k, a, b in (("wing", 0.1, 0.35), ("main", 0.35, 0.65), ("wing", 0.65, 0.9))]
        form = {"parts": [part("wing", 15), part("main", 18), part("wing", 15)]}
        for grand, drawn in ({"columns": 6, "straight": True}, True), ({"columns": 6, "straight": False}, False), (None, False):
            got = outlined(dict(form, **({"grand": grand} if grand else {})), blocks, 1.5)
            self.assertEqual(bool(got.get("drawn")), drawn)
            self.assertEqual("below_m" in got["parts"][0], bool(grand))

    def test_the_loop_does_not_resize_an_outlined_front(self):
        from blueprint.refine import resizes
        drawn, plain = {"form": {"drawn": True}}, {"form": {}}
        self.assertTrue(resizes({"op": "storeys", "part": 2, "delta": -1}, drawn))
        self.assertFalse(resizes({"op": "window_style", "part": 0}, drawn))
        self.assertFalse(resizes({"op": "storeys", "part": 2, "delta": -1}, plain))

    def test_a_classical_tower_has_a_base_a_shaft_and_a_crown(self):
        from blueprint import grand
        ys = [5 * k + 1 for k in range(20)]
        bp = load({"masses": [{"id": "p0", "x": 0, "z": 0, "w": 24, "d": 24, "y": 0, "walls": 100, "storey_h": 5, "roof": {"type": "flat"}}],
                   "openings": [{"kind": "window", "mass": "p0", "side": "south", "u": u, "y": y, "w": 2, "h": 3} for y in ys for u in (3, 9, 15)],
                   "materials": {"wall": "calcite"}, "features": [], "meta": {"style": "beaux_arts", "kind": "office"}})
        got = load(grand.finish(bp, None, 0.0, (66, 0, 9)))
        tall = [o for o in got["openings"] if o["kind"] == "window" and o["h"] > 5]
        self.assertEqual((len(tall), {o["style"] for o in tall}), (3, {"arched"}))
        self.assertGreaterEqual(sum(f["kind"] == "relief" for f in got["features"]), 8)
        self.assertEqual(got["materials"]["wall"], "mushroom_stem")
        b = build(got)
        self.assertEqual(b["dims"][0], 24 + 6)                              # its cornice stands three blocks out

    def test_gables_as_low_as_a_temples(self):
        rise = lambda p: top(build(load(house(pitch=p, ridge="z")))) - 4      # noqa: E731
        self.assertTrue(rise(0.25) <= rise(1 / 3) <= rise(0.5))
        with self.assertRaises(BlueprintError):
            load(house(pitch=0.37))

    def test_columns_are_round_and_the_same_all_round(self):
        from blueprint.monument import arch_rows, shaft
        self.assertEqual([len(shaft(n)) for n in (1, 2, 3, 4)], [1, 4, 5, 12])
        for n in (3, 4):
            self.assertEqual(set(shaft(n)), {(b, n - 1 - a) for a, b in shaft(n)})
        self.assertEqual(sorted(arch_rows(9)), arch_rows(9))
        self.assertLess(2 * max(arch_rows(9)), 9)


class Stages(unittest.TestCase):
    """Towers built from their outline (`stages`)."""

    @staticmethod
    def photo(rows, colour=(205, 170, 120)):
        """A tower on a blue sky: (height in pixels, half width) from its top down."""
        rgb, mask, y = np.full((520, 200, 3), (60, 110, 200), np.uint8), np.zeros((520, 200), bool), 10
        for h, a, b in rows:
            for k in range(h):
                half = int(round(a + (b - a) * k / h))
                mask[y, 100 - half:100 + half + 1] = True
                y += 1
        rgb[mask] = colour
        return rgb, mask, [0.35, 0.1, 0.65, y / 520]

    def test_a_clock_towers_stages(self):
        from blueprint import stages
        rgb, mask, wall = self.photo([(90, 1, 18), (40, 18, 18), (40, 20, 34), (90, 34, 34), (230, 28, 28)])
        got = stages.read(rgb, mask, None, wall)
        self.assertAlmostEqual(got["slim"], 490 / 57, 0)
        wide = [round((s["wide"][0] + s["wide"][1]) / 2, 1) for s in got["stages"] if s["to"] - s["from"] > 0.05]
        self.assertEqual(wide[:2], [1.0, 1.2])                              # the shaft, and the wider stage over it
        self.assertLess(got["stages"][-1]["wide"][1], 0.2)
        got["clock"] = {"at": 0.55, "r": 0.4, "gilt": False, "panel": [60, 2, 20]}
        self.assertTrue(stages.staged(got, "clock_tower"))
        self.assertFalse(stages.staged(got, "lighthouse"))
        bp = load(stages.compose({"stages": got, "wall": {"material": "stone", "colour": "tan"}, "parts": []}, "gothic", "clock_tower", None))
        self.assertTrue(any(f["kind"] == "clock" for f in bp["features"]))
        b = build(bp)
        self.assertGreater(b["dims"][1], 4 * b["dims"][0])

    def test_wings_that_end_one_after_another(self):
        from blueprint import stages
        side = lambda *hs: [[0.0, 0.8], *([h, 0.8 - 0.1 * (k + 1)] for k, h in enumerate(hs))]      # noqa: E731
        got = {"slim": 6.0, "left": side(0.1, 0.3, 0.5, 0.7), "right": side(0.2, 0.4, 0.6, 0.8), "belts": [0.25],
               "stages": [{"from": 0.0, "to": 0.9, "wide": [1.0, 0.4], "lab": [60, -1, -8], "glint": [70, 0, -5], "shade": [45, -1, -12], "dark": None},
                          {"from": 0.9, "to": 1.0, "wide": [0.1, 0.0], "lab": [70, 0, 0], "glint": [70, 0, 0], "shade": [60, 0, 0], "dark": None}]}
        self.assertTrue(stages.winged(got))
        self.assertFalse(stages.winged(dict(got, right=got["left"])))       # both sides at once: a stepped tower
        form = {"stages": got, "wall": {"material": "glass", "colour": "blue"}, "parts": []}
        bp = stages.compose(form, "modern", "skyscraper", None)
        b = build(load(bp))
        from blueprint.edits import check_parts
        from blueprint.refine import evaluate_bp
        res = evaluate_bp(bp, {"camera": {"yaw": 0.0, "eye": 0.2, "dist": 6.0, "tilt": 0.0}, "size": 128, "photo_facts": None})
        self.assertEqual(len(check_parts(res["bp"], {"form": form, "style": "modern", "kind": "skyscraper", "adjust": {}})[0]), 1)
        solid = b["shape"] > 0
        width = lambda y: int(solid[:, y].any(1).sum())      # noqa: E731
        self.assertTrue(width(5) > width(b["dims"][1] // 2) > width(int(0.85 * b["dims"][1])))


class Podium(unittest.TestCase):
    """The wide base a tower stands on (`podium`)."""

    @staticmethod
    def photo(terraces, beside=(), clip=8):
        """A tower 40 wide and 400 high on terraces [(reach, height), ...], its cut-out no wider than `clip` past its shaft, with
        other things of its class beside it [(x0, x1, height), ...]."""
        rgb, own = np.full((480, 400, 3), (90, 150, 230), np.uint8), np.zeros((480, 400), bool)
        own[50:450, 180:220] = True
        for r, h in terraces:
            own[450 - h:450, 180 - r:220 + r] = True
        mask = own.copy()
        mask[:, :180 - clip] = mask[:, 220 + clip:] = False
        for x0, x1, h in beside:
            own[450 - h:450, x0:x1] = True
        rgb[own] = (120, 120, 125)
        rgb[450:] = (80, 120, 60)
        labels = np.where(own, 48, 2).astype(np.uint8)
        labels[450:] = 9
        return rgb, mask, labels, [0.44, 0.1, 0.56, 450 / 480]

    def test_terraces_are_read_from_the_widest_up(self):
        from blueprint import podium
        got = podium.read(*self.photo([(40, 12), (18, 24)]))
        self.assertEqual(len(got["tiers"]), 2)
        for (r, h), (a, b) in zip(got["tiers"], [(40, 12), (18, 24)]):
            self.assertAlmostEqual(r, a, delta=2)
            self.assertAlmostEqual(h, b, delta=2)
        self.assertEqual(got["shaft"], [180, 220])

    def test_what_is_no_base(self):
        from blueprint import podium
        for name, args in {"none": ([],), "a building on one side": ([], [(222, 262, 20)]), "a street": ([(180, 16)],),
                           "higher buildings on both sides": ([], [(140, 178, 200), (222, 262, 180)]),
                           "far wider on one side": ([(6, 14)], [(226, 290, 14)])}.items():
            self.assertIsNone(podium.read(*self.photo(*args)), name)
        got = podium.read(*self.photo([(30, 14)], [(100, 150, 60), (250, 300, 60)]))      # the next buildings rise again
        self.assertAlmostEqual(got["tiers"][0][0], 30, delta=3)

    def test_only_towers_and_only_a_sure_one(self):
        from blueprint import podium
        rgb, mask, labels, wall = self.photo([(40, 12), (18, 24)])
        block = [{"wall": wall}]
        got = podium.find("skyscraper", block, rgb, mask, labels, [[185, 440, 215, 446], [10, 10, 20, 20]])
        self.assertEqual(got["entrance"]["box"], [185, 440, 215, 450])
        self.assertIsNone(podium.find("windmill", block, rgb, mask, labels, []))
        self.assertIsNone(podium.find("skyscraper", block * 2, rgb, mask, labels, []))
        self.assertIsNone(podium.sure({"base": dict(got, **{"is": "others"})}))
        self.assertIsNone(podium.sure({"base": dict(got, **{"is": None})}))
        self.assertIsNone(podium.sure({}))
        self.assertTrue(podium.sure({"base": dict(got, **{"is": "base"})}))
        self.assertEqual(podium.widened({"frame": [170, 50, 230, 448]}, got), {"frame": [140, 50, 260, 450], "frame_first": [170, 50, 230, 448]})

    def test_a_drum_by_its_light(self):
        from blueprint import podium
        x = np.linspace(-1, 1, 48)
        self.assertTrue(podium.shaded(np.tile(80 - 45 * x ** 2, (20, 1))))
        for light in (np.full(48, 60.0), 60 + 30 * x, 60 - 8 * x ** 2, np.where(np.abs(x) < 0.3, 80.0, 20.0)):
            self.assertFalse(podium.shaded(np.tile(light, (20, 1))))

    BASE = {"tiers": [[40, 30], [18, 48]], "box": [60, 470, 240, 518], "shaft": [100, 200], "top": 18, "of": 48, "lab": [62, 2, 12], "is": "base",
            "entrance": {"box": [135, 490, 165, 518], "lab": [70, 1, 8], "is": "round"}}

    def test_every_kind_of_tower_stands_on_it(self):
        from blueprint.compose import compose
        for shape, wall, more in (("box", "stone", {}), ("round", "concrete", {}), ("box", "glass", {"tiers": [18, 8, 4]}), ("octagonal", "brick", {})):
            form = {"parts": [{"part": "main", "storeys": 30, "roof": "flat", "shape": shape}], "wall": {"material": wall}, "podium": self.BASE, **more}
            bp = load(compose(form, "modern", "skyscraper"))
            ms, b = {m["id"]: m for m in bp["masses"]}, build(bp)
            self.assertEqual(b["warnings"], [], shape)
            self.assertTrue(ms["podium"]["w"] > ms["podium1"]["w"] > ms["p0"]["w"])
            self.assertLess(ms["podium"]["walls"], ms["podium1"]["walls"])
            doors = [o for o in bp["openings"] if o["kind"] == "door"]
            self.assertEqual([o["mass"] for o in doors], ["entrance"])
            low = [o for o in bp["openings"] if o["mass"] == "p0" and o["y"] <= ms["podium1"]["walls"]]
            self.assertEqual(low, [])                                        # no windows inside its base
            self.assertEqual(ms["entrance"]["shape"], "round")
            solid = b["shape"] > 0
            width = lambda y: int(solid[:, y].any(1).sum())      # noqa: E731,B023
            self.assertTrue(width(3) > width(ms["podium"]["walls"] + 2) > width(ms["podium1"]["walls"] + 5))

    def test_wings_stand_on_it_and_a_plain_entrance(self):
        from blueprint import podium
        main = {"id": "p0", "x": 0, "z": 0, "w": 21, "d": 20, "walls": 90, "shape": "tripod", "arm": 3, "setbacks": [[0, [11.0, 10.0, 11.0], 3], [40, [7.0, 7.0, 7.0], 3]],
                "storey_h": 3, "floors": [0], "corner_trim": False, "roof": {"type": "flat", "overhang": 0, "parapet": 0}}
        bp = {"materials": {"wall": "gray_stained_glass"}, "masses": [main], "openings": [], "features": []}
        podium.put_under(bp, main, dict(self.BASE, entrance={"box": [135, 490, 165, 518], "is": "none"}), 0.2, 0.2, "gray_stained_glass", ["stone"], 3)
        self.assertEqual([m["id"] for m in bp["masses"]], ["p0", "podium", "podium1"])
        self.assertEqual([(o["mass"], o["kind"]) for o in bp["openings"]], [("podium", "door")])
        from blueprint.build import footprint, wings_middle
        bp = load(bp)
        self.assertTrue(np.allclose(wings_middle(bp["masses"][0]), wings_middle(bp["masses"][1])))
        self.assertLess(footprint(bp["masses"][0]), footprint(bp["masses"][1]))      # it reaches out on every side
        self.assertEqual(build(bp)["warnings"], [])


if __name__ == "__main__":
    unittest.main()


def at(b, x, y, z):
    """(shape, material) at blueprint coordinates, air outside the grid."""
    ox, oy, oz = b["origin"]
    i, j, k = x - ox, y - oy, z - oz
    if not (0 <= i < b["shape"].shape[0] and 0 <= j < b["shape"].shape[1] and 0 <= k < b["shape"].shape[2]):
        return "air", None
    return cell(b, x, y, z)


def column(b, x, z):
    """The rows of (x, z) that hold a block."""
    ox, oy, oz = b["origin"]
    if not (0 <= x - ox < b["shape"].shape[0] and 0 <= z - oz < b["shape"].shape[2]):
        return []
    return [oy + j for j in np.nonzero(b["shape"][x - ox, :, z - oz])[0]]


class Structures(unittest.TestCase):
    """The builder's newer parts: barrel and butterfly roofs, clipped gables, a cut-flat top with a
    rail, onion domes, open masses, decks, verandas, steps, clocks, turrets, tanks, fire escapes,
    round windows."""

    def mass(self, **kw):
        m = {"id": "m", "x": 0, "z": 0, "w": 11, "d": 9, "walls": 6, "storey_h": 5, "corner_trim": False,
             "roof": {"type": "flat"}}
        m.update(kw)
        return m

    def test_a_barrel_roof_arcs_and_its_ends_follow_it(self):
        b = build({"masses": [self.mass(roof={"type": "barrel", "pitch": 1.0, "overhang": 0})]})
        tops = [max(column(b, 5, z)) for z in range(0, 9)]
        self.assertEqual(tops, tops[::-1])                       # symmetric across the span
        self.assertGreater(tops[4], tops[0] + 2)                 # higher in the middle
        self.assertEqual(max(column(b, 0, 4)), tops[4])          # the end wall rises to the arc

    def test_a_butterfly_roof_falls_to_a_valley(self):
        b = build({"masses": [self.mass(roof={"type": "butterfly", "pitch": 0.5})]})
        self.assertGreater(max(column(b, 5, 0)), max(column(b, 5, 4)))

    def test_a_clipped_gable_cuts_its_peak_back(self):
        plain = build({"masses": [self.mass(roof={"type": "gable", "ridge": "x", "pitch": 1.0})]})
        clipped = build({"masses": [self.mass(roof={"type": "gable", "ridge": "x", "pitch": 1.0, "clip": 2})]})
        self.assertLess(max(column(clipped, 0, 4)), max(column(plain, 0, 4)))     # the end wall's peak
        self.assertEqual(max(column(clipped, 5, 4)), max(column(plain, 5, 4)))    # the ridge itself

    def test_a_cut_hip_carries_a_railing(self):
        b = build({"masses": [self.mass(w=11, d=11, roof={"type": "hip", "pitch": 1.0, "deck": 2, "rail": True})]})
        fences = [p for p in zip(*np.nonzero(b["shape"] == V.SHAPE_INDEX["fence"]))]
        self.assertTrue(fences)

    def test_an_onion_dome_bulges_past_its_neck(self):
        b = build({"masses": [self.mass(w=9, d=9, walls=4, roof={"type": "dome", "profile": "onion"})]})
        widths = {}
        for (x, y, z) in zip(*np.nonzero(b["shape"])):
            yy = y + b["origin"][1]
            if yy > 4:
                widths.setdefault(yy, set()).add(x + b["origin"][0])
        spans = [max(v) - min(v) for _, v in sorted(widths.items())]
        self.assertGreater(max(spans), spans[0])                 # wider above its foot
        self.assertGreater(len(spans), 9)                        # and taller than it is wide

    def test_an_open_mass_stands_on_posts(self):
        b = build({"masses": [self.mass(open=True, bay=5, rail=True)]})
        self.assertEqual(at(b, 0, 2, 8)[0], "full")              # a corner post
        self.assertEqual(at(b, 2, 3, 8)[0], "air")               # open between the posts
        self.assertEqual(at(b, 2, 1, 8)[0], "fence")             # the rail at its foot
        self.assertEqual(at(b, 2, 5, 8)[0], "full")              # the beam round its top

    def test_a_deck_stands_on_posts_down_to_the_ground(self):
        bp = {"masses": [self.mass(y=3)], "site": {"ground": [{"x0": -5, "x1": 20, "z0": -5, "z1": 20, "top": 0}]},
              "features": [{"kind": "deck", "mass": "m", "side": "south", "u": 2, "w": 7, "depth": 3, "y": 0}]}
        b = build(bp)
        self.assertEqual(at(b, 2, 3, 11)[0], "full")             # the deck, level with the floor
        self.assertEqual(at(b, 2, 1, 11)[0], "fence")            # a post under its edge
        self.assertEqual(at(b, 5, 4, 11)[0], "fence")            # the railing on it

    def test_a_veranda_has_a_floor_and_a_railing_on_each_level(self):
        b = build({"masses": [self.mass(walls=11)],
                   "features": [{"kind": "veranda", "mass": "m", "side": "south", "u": 0, "w": 11, "depth": 2,
                                 "levels": 2}]})
        self.assertEqual(at(b, 1, 5, 10)[0], "full")             # the upper floor
        self.assertEqual(at(b, 1, 6, 10)[0], "fence")            # its railing

    def test_steps_climb_to_a_raised_door(self):
        b = build({"masses": [self.mass(walls=10)],
                   "openings": [{"mass": "m", "side": "south", "kind": "door", "u": 5, "y": 3, "w": 1}],
                   "features": [{"kind": "steps", "mass": "m", "side": "south", "u": 5, "w": 1, "top": 2,
                                 "rise": 3}]})
        self.assertEqual([at(b, 5, 2 - i, 9 + i)[0] for i in range(3)], ["stairs_north"] * 3)

    def test_a_clock_face_and_its_hands(self):
        b = build({"masses": [self.mass(w=7, d=7, walls=16)],
                   "features": [{"kind": "clock", "mass": "m", "side": "south", "r": 2}]})
        mats = {at(b, x, y, 6)[1] for x in range(0, 7) for y in range(8, 15)}
        self.assertTrue({"smooth_quartz", "black_concrete"} <= mats)

    def test_a_corner_turret_stands_out_from_the_corner_under_a_cone(self):
        b = build({"masses": [self.mass(walls=10)],
                   "features": [{"kind": "turret", "mass": "m", "corner": "front_right", "r": 2, "start": 4,
                                 "top": 3}]})
        self.assertNotEqual(at(b, 12, 6, 8)[0], "air")           # its wall, outside the mass's corner
        self.assertEqual(at(b, 12, 2, 8)[0], "air")              # nothing under it: corbelled out
        self.assertGreater(max(column(b, 10, 8)), 13)            # its cone over the eave

    def test_a_water_tank_on_legs(self):
        b = build({"masses": [self.mass(x=20)], "features": [{"kind": "tank", "x": 4, "z": 4, "r": 3, "h": 4, "y": 8}]})
        self.assertEqual(at(b, 6, 3, 4)[0], "wall")              # a leg
        self.assertNotEqual(at(b, 1, 10, 4)[0], "air")           # the drum

    def test_a_fire_escape_has_a_landing_on_each_upper_floor(self):
        b = build({"masses": [self.mass(walls=14, storey_h=4)],
                   "features": [{"kind": "fire_escape", "mass": "m", "side": "south", "u": 2, "w": 4}]})
        self.assertEqual([at(b, 3, fl, 10)[0] for fl in (4, 8)], ["slab_top"] * 2)     # the floors over the ground's

    def test_a_jettied_storey_stands_out_and_its_windows_follow(self):
        b = build({"masses": [self.mass(walls=10, jetty=1, jetty_sides=["south"],
                                        roof={"type": "gable", "ridge": "x", "pitch": 1.0})],
                   "openings": [{"mass": "m", "side": "south", "kind": "window", "u": 3, "y": 1, "w": 2, "h": 2},
                                {"mass": "m", "side": "south", "kind": "window", "u": 3, "y": 6, "w": 2, "h": 2}]})
        self.assertEqual(at(b, 1, 2, 8)[1], "birch_planks")      # the ground storey's front wall
        self.assertEqual(at(b, 1, 7, 9)[1], "birch_planks")      # the one over it, a block out
        self.assertEqual(at(b, 1, 7, 8)[0], "air")               # inside it
        self.assertEqual((at(b, 3, 2, 8)[1], at(b, 3, 7, 9)[1]), ("glass", "glass"))   # each window in its wall
        self.assertEqual(at(b, 5, 5, 9)[1], "spruce_planks")     # the beam under the overhang
        self.assertEqual(max(column(b, 5, 10)), 9)               # the eave a block out from the jettied top

    def test_a_round_window_rises_into_the_gable(self):
        b = build({"masses": [self.mass(walls=6, roof={"type": "gable", "ridge": "z", "pitch": 1.0})],
                   "openings": [{"mass": "m", "side": "south", "kind": "round", "u": 3, "y": 5, "w": 5, "h": 5}]})
        self.assertEqual(at(b, 5, 7, 8)[1], "glass")             # glass above the walls' top row


class ComposeStructures(unittest.TestCase):
    """What the form's newer fields make: open sides, decks, verandas, steps, clocks, turrets, roof
    decks, rose windows, tanks, eaves, and the new roof words."""

    def compose(self, form, style="suburban", kind="house"):
        from blueprint.compose import compose
        bp = compose(form, style, kind)
        load(bp)
        b = build(bp)
        self.assertEqual(b["warnings"], [])
        return bp

    def form(self, **flags):
        f = {"parts": [{"part": "main", "width_m": 14, "depth_m": 9, "storeys": 2, "eave_m": 6, "roof": "hip",
                        "ridge": "parallel", "pitch_deg": 30, "front": {"door": True}}]}
        f.update(flags)
        return f

    def kinds(self, bp):
        return [f["kind"] for f in bp["features"]]

    def test_eaves(self):
        self.assertEqual(self.compose(self.form(eaves="deep"))["masses"][0]["roof"]["overhang"], 2)
        self.assertEqual(self.compose(self.form(eaves="flush"))["masses"][0]["roof"]["overhang"], 0)

    def test_open_sides_and_car_parks_stand_on_posts_without_windows(self):
        bp = self.compose(self.form(open_sides=True), "modern", "pavilion")
        self.assertTrue(bp["masses"][0]["open"])
        self.assertFalse([o for o in bp["openings"] if o["mass"] == bp["masses"][0]["id"]])
        bp = self.compose({"parts": [{"part": "main", "storeys": 4, "roof": "flat"}]}, "modern", "parking")
        self.assertTrue(bp["masses"][0]["open"] and bp["masses"][0]["rail"])

    def test_a_deck_and_a_veranda(self):
        self.assertIn("deck", self.kinds(self.compose(self.form(deck="side"))))
        bp = self.compose(self.form(porch="front", veranda={"levels": 2}))
        self.assertIn("veranda", self.kinds(bp))
        self.assertNotIn("porch", self.kinds(bp))                # the veranda replaces the porch

    def test_steps_raise_the_door_over_them(self):
        plain = self.compose(self.form())
        bp = self.compose(self.form(steps="stoop"))
        door = lambda b: next(o for o in b["openings"] if o["kind"] == "door")      # noqa: E731
        st = next(f for f in bp["features"] if f["kind"] == "steps")
        self.assertGreater(door(bp)["y"], door(plain)["y"])
        self.assertEqual(st["top"], door(bp)["y"] - 1)

    def test_a_clock_goes_on_the_tower(self):
        form = {"parts": [{"part": "main", "storeys": 2, "roof": "gable"}, {"part": "tower", "storeys": 5,
                                                                          "roof": "pyramid"}], "clock": True}
        bp = self.compose(form, "gothic", "church")
        self.assertEqual(next(f for f in bp["features"] if f["kind"] == "clock")["mass"], bp["masses"][1]["id"])

    def test_corner_turrets_a_roof_deck_a_rose_window(self):
        bp = self.compose(self.form(corner_turrets=2, roof_deck=True, rose_window=True), "medieval", "castle")
        self.assertEqual(self.kinds(bp).count("turret"), 2)
        self.assertTrue(bp["masses"][0]["roof"].get("deck") or bp["masses"][0]["roof"].get("rail"))
        self.assertTrue(any(o["kind"] == "round" for o in bp["openings"]))

    def test_a_jetty(self):
        self.assertEqual(self.compose(self.form(jetty=True), "tudor")["masses"][0]["jetty"], 1)

    def test_a_marquee_over_the_door_and_a_glasshouse(self):
        bp = self.compose(self.form(marquee=True), "art_deco", "theatre")
        mq = next(f for f in bp["features"] if f["kind"] == "marquee")
        door = next(o for o in bp["openings"] if o["kind"] == "door")
        self.assertTrue(mq["u"] <= door["u"] < mq["u"] + mq["w"] and mq["y"] > door["y"])
        bp = self.compose(self.form(), "victorian", "greenhouse")
        self.assertEqual(bp["masses"][0]["materials"]["roof"], "glass")
        self.assertIn("curtain", bp["masses"][0]["decor"])

    def test_windows_either_side_of_a_middle_door(self):
        f = self.form(symmetric=True)
        f["parts"][0]["front"] = {"door": True, "ground_windows": 4}
        bp = self.compose(f)
        door = next(o for o in bp["openings"] if o["kind"] == "door")
        ground = [o for o in bp["openings"] if o["kind"] == "window" and o["side"] == "south" and o["y"] < door["y"] + 2]
        self.assertEqual(sum(o["u"] < door["u"] for o in ground), sum(o["u"] > door["u"] for o in ground))
        self.assertEqual(len(ground), 4)

    def test_without_a_main_part_the_biggest_takes_the_entrance(self):
        form = {"parts": [{"part": "wing", "width_m": 10, "storeys": 2, "roof": "flat", "front": {"door": False}},
                          {"part": "tower", "width_m": 6, "storeys": 5, "roof": "pyramid"},
                          {"part": "wing", "width_m": 16, "storeys": 2, "roof": "flat", "front": {"door": True}}],
                "portico": {"columns": 4, "pediment": True}, "steps": "wide"}
        bp = self.compose(form, "beaux_arts", "government")
        on = {f["kind"]: f["mass"] for f in bp["features"]}
        self.assertEqual((on["portico"], on["steps"]), ("p2", "p2"))

    def test_a_tower_in_the_middle_clears_the_ridge(self):
        form = {"parts": [{"part": "main", "width_m": 18, "depth_m": 12, "storeys": 2, "roof": "gable",
                           "ridge": "perpendicular", "pitch_deg": 45}],
                "towers": {"count": 1, "where": "centre", "roof": "pyramid"}, "clock": True}
        bp = self.compose(form, "victorian", "school")
        main, tower = bp["masses"][0], bp["masses"][1]
        ridge = main["walls"] + round((main["w"] / 2 + 1) * main["roof"]["pitch"])
        self.assertGreater(tower["walls"], ridge)

    def test_a_low_round_roof_keeps_its_slope_and_a_car_parks_tower_its_walls(self):
        form = {"parts": [{"part": "main", "storeys": 2, "roof": "gable"},
                          {"part": "wing", "storeys": 1, "shape": "round", "roof": "cone", "pitch_deg": 20}]}
        self.assertTrue(self.compose(form, "romanesque", "church")["masses"][1]["roof"]["keep_pitch"])
        form = {"parts": [{"part": "main", "storeys": 4, "roof": "flat"}, {"part": "tower", "storeys": 6, "roof": "flat"}]}
        bp = self.compose(form, "modern", "parking")
        self.assertEqual([bool(m.get("open")) for m in bp["masses"][:2]], [True, False])

    def test_earth_coloured_stucco_and_adobe_beams(self):
        f = self.form(wall={"material": "stucco", "colour": "tan"})
        f["parts"][0]["roof"] = "flat"
        bp = self.compose(f, "adobe")
        self.assertEqual(bp["materials"]["wall"], "white_terracotta")
        self.assertIn("vigas", bp["masses"][0]["decor"])

    def test_a_bell_gable_deep_flat_eaves_and_a_portico_over_a_porch(self):
        f = self.form(bell_gable=True)
        f["parts"][0].update(roof="gable", ridge="perpendicular")
        self.assertIn("bell_gable", self.kinds(self.compose(f, "mediterranean", "church")))
        f = self.form(eaves="deep")
        f["parts"][0]["roof"] = "flat"
        self.assertEqual(self.compose(f, "modern")["masses"][0]["roof"]["overhang"], 2)
        bp = self.compose(self.form(porch="front", portico={"columns": 6, "pediment": True}, veranda={"levels": 2}),
                          "neoclassical", "mansion")
        self.assertEqual([k for k in self.kinds(bp) if k in ("porch", "portico", "veranda")], ["portico"])

    def test_tiers_for_any_kind_and_a_japanese_castles_stacked_roofs(self):
        f = self.form(tiers=[1, 2, 3, 4])
        f["parts"][0].update(storeys=8, roof="flat")
        self.assertGreaterEqual(sum(1 for m in self.compose(f, "other", "mosque_temple")["masses"]
                                    if str(m["id"]).startswith("tier")), 2)
        f = self.form()
        f["parts"][0].update(storeys=5, roof="pagoda")
        self.assertGreater(len(self.compose(f, "japanese", "castle")["masses"]), 3)
        # read with a hip-and-gable roof and a tower in the middle (its top tier): stacked, no tower
        f = self.form(towers={"count": 1, "shape": "square", "roof": "spire", "where": "centre"})
        f["parts"][0].update(storeys=5, roof="hip_and_gable")
        bp = self.compose(f, "japanese", "castle")
        self.assertGreater(len(bp["masses"]), 3)
        self.assertFalse([m for m in bp["masses"] if str(m["id"]).startswith("tower")])

    def test_a_stepped_tower_has_no_floors_beside_its_upper_steps(self):
        from blueprint.build import footprint
        f = {"parts": [{"part": "main", "storeys": 30, "roof": "spire", "width_m": 30}], "tiers": [10, 10, 10], "crown": "stepped"}
        bp = self.compose(f, "art_deco", "skyscraper")
        steps = [m for m in bp["masses"] if m["id"] == "p0" or str(m["id"]).startswith("tier")]
        self.assertEqual(len(steps), 3)
        self.assertLess(max(steps[0]["floors"]), steps[0]["walls"])
        self.assertEqual([m["roof"]["type"] for m in steps], ["flat"] * 3)
        b, second = build(bp), steps[1]
        row = second["y"] + second["walls"] // 2 - b["origin"][1]
        self.assertLessEqual(int(b["shape"][:, row].any(axis=1).sum()), second["w"] + 2)
        self.assertEqual(len({x for x, z in footprint(second)}), second["w"])

    def test_the_roof_of_a_stepped_building_is_on_its_top_step(self):
        f = self.form(tiers=[2, 2, 2])
        f["parts"][0].update(storeys=6, roof="pyramid")
        steps = [m for m in self.compose(f, "other", "mosque_temple")["masses"] if m["id"] == "p0" or str(m["id"]).startswith("tier")]
        self.assertEqual([m["roof"]["type"] for m in steps], ["flat", "flat", "pyramid"])

    def test_no_building_is_higher_than_a_world(self):
        from blueprint.compose import TALL, _height
        for storeys, extra in ((80, {"crown": "spire"}), (110, {}), (110, {"crown": "antenna"}), (100, {"tiers": [40, 30, 30], "crown": "spire"}),
                               (90, {"towers": {"count": 2, "roof": "spire", "where": "corners"}})):
            f = {"parts": [{"part": "main", "storeys": storeys, "roof": "flat", "window_style": "curtain"},
                           {"part": "wing", "storeys": storeys // 2, "roof": "flat"}], **extra}
            bp = self.compose(f, "modern", "skyscraper")
            high = build(bp)["shape"].shape[1]
            self.assertLessEqual(high, TALL + 8, (storeys, extra))
            self.assertGreater(high, TALL * 0.7, (storeys, extra))          # as high as it can be
            self.assertLess(abs(high - _height(bp)), 12)
            main, wing = bp["masses"][0], bp["masses"][1]
            if not extra:
                self.assertAlmostEqual(wing["walls"] / main["walls"], 0.5, delta=0.05)

    def test_a_crown_read_again_as_a_tower_is_built_once(self):
        f = {"parts": [{"part": "main", "storeys": 30, "roof": "flat"}], "crown": "spire",
             "towers": {"count": 1, "shape": "square", "roof": "spire", "where": "centre"}}
        ids = [str(m["id"]) for m in self.compose(f, "modern", "skyscraper")["masses"]]
        self.assertFalse([i for i in ids if i.startswith("tower")])
        self.assertTrue({"crown", "spire"} <= set(ids))
        f["towers"] = {"count": 2, "shape": "square", "roof": "flat", "where": "corners"}      # not the crown
        self.assertTrue([m for m in self.compose(f, "modern", "skyscraper")["masses"] if str(m["id"]).startswith("tower")])

    def test_what_crowns_a_narrowing_tower_fits_its_top(self):
        f = {"parts": [{"part": "main", "storeys": 60, "roof": "flat"}], "crown": "spire", "tapered": True}
        bp = self.compose(f, "modern", "skyscraper")
        ms = {m["id"]: m for m in bp["masses"]}
        self.assertGreater(ms["p0"].get("taper", 0), 0)
        self.assertLessEqual(ms["crown"]["w"], ms["p0"]["w"] - 2 * ms["p0"]["taper"])
        self.assertLess(ms["spire"]["w"], ms["crown"]["w"])
        b, m = build(bp), ms["p0"]                                           # no sill hangs beside the narrower walls
        row = m["y"] + m["walls"] - 3 - b["origin"][1]
        for y in range(row - 6, row):
            self.assertLessEqual(int(b["shape"][:, y].any(axis=1).sum()), m["w"] - 2 * m["taper"] + 4)

    def test_a_belvedere_read_as_a_tower_and_a_cupola_is_the_cupola(self):
        f = self.form(cupola=True, towers={"count": 1, "shape": "octagonal", "roof": "spire", "where": "centre"})
        bp = self.compose(f, "victorian", "mansion")
        self.assertFalse([m for m in bp["masses"] if str(m["id"]).startswith("tower")])
        self.assertTrue(any(x["kind"] == "lantern" for x in bp["features"]))
        bp = self.compose(f, "victorian", "government")                 # a town hall keeps its tower
        self.assertTrue([m for m in bp["masses"] if str(m["id"]).startswith("tower")])

    def test_a_bandstands_dome_is_its_low_roof(self):
        # its ring of columns read as a portico too, its dome as a capitol's ("large, on a drum")
        f = {"parts": [{"part": "main", "shape": "round", "width_m": 12, "storeys": 1, "roof": "dome"}],
             "open_sides": True, "dome": {"size": "large", "drum": True}, "portico": {"columns": 12}}
        bp = self.compose(f, "neoclassical", "pavilion")
        d = next(x for x in bp["features"] if x["kind"] == "dome")
        m = bp["masses"][0]
        self.assertEqual((d["r"], d["drum"], d["squash"]), (min(m["w"], m["d"]) // 2, 0, 0.5))
        self.assertNotIn("portico", self.kinds(bp))

    def test_a_barrel_roofs_curved_end_faces_the_camera(self):
        f = self.form()
        f["parts"][0].update(roof="barrel", ridge="parallel", roof_seen={"front_top": "other"})
        self.assertEqual(self.compose(f, "industrial", "warehouse")["masses"][0]["roof"]["ridge"], "z")
        f["parts"][0]["roof_seen"] = {"front_top": "eave"}
        self.assertEqual(self.compose(f, "industrial", "warehouse")["masses"][0]["roof"]["ridge"], "x")

    def test_arches_in_plaster_have_no_frame(self):
        f = self.form(arcade=True, wall={"material": "stucco", "colour": "white"})
        bp = self.compose(f, "mediterranean")
        arches = [o for o in bp["openings"] if o["kind"] == "arch"]
        self.assertTrue(arches and all(o["frame"] is False for o in arches))
        b = build(bp)
        a, m = arches[0], bp["masses"][0]
        z = m["z"] + m["d"] - 1                                           # the south wall
        self.assertEqual(at(b, m["x"] + a["u"], m["y"] + a["y"] + a["h"] - 1, z)[1], bp["materials"]["wall"])
        f["wall"] = {"material": "stone", "colour": "beige"}
        self.assertTrue(all(o.get("frame", True) for o in self.compose(f, "romanesque")["openings"]
                            if o["kind"] == "arch"))

    def test_pink_walls_and_coloured_trim(self):
        from blueprint.compose import palette
        mats = palette({"wall": {"material": "stucco", "colour": "pink"}, "trim_colour": "blue"}, "mediterranean")
        self.assertEqual((mats["wall"], mats["trim"]), ("white_terracotta", "light_blue_concrete"))
        self.assertEqual(mats["shutter"], "warped_planks")                    # blue shutters
        mats = palette({"wall": {"material": "wood_siding", "colour": "pink"}, "trim_colour": "gold"}, "victorian")
        self.assertEqual((mats["wall"], mats["trim"]), ("cherry_planks", "yellow_terracotta"))

    def test_upper_windows_narrow_to_fit_the_count(self):
        f = self.form()
        f["parts"][0].update(width_m=5, windows_across=3)
        bp = self.compose(f)
        self.assertFalse([c for c in bp["meta"]["conflicts"] if "windows across" in c])

    def test_a_cupola_stands_on_the_roof(self):
        f = self.form(cupola=True)
        bp = self.compose(f, "victorian", "mansion")
        lan = next(x for x in bp["features"] if x["kind"] == "lantern")
        self.assertTrue(lan["on_roof"] and lan["w"] in (3, 5))
        b = build(bp)
        m = bp["masses"][0]
        cx, cz = m["x"] + m["w"] // 2, m["z"] + m["d"] // 2
        self.assertGreater(max(column(b, cx, cz)), m["walls"] + 3)       # above the hip's peak

    def test_a_water_tower(self):
        bp = self.compose({"parts": [{"part": "main", "storeys": 6, "roof": "flat"}], "tank": True}, "industrial",
                          "tower")
        self.assertTrue(bp["masses"][0]["open"])
        self.assertIn("tank", self.kinds(bp))
        # a brick shaft carries its tank; the crown and cupola asked on it would stand inside the tank
        bp = self.compose({"parts": [{"part": "tower", "shape": "round", "storeys": 3, "roof": "cone",
                                      "roof_seen": {"tower_top": "lantern"}}],
                           "tank": True, "crown": "spire", "cupola": True, "wall": {"material": "brick", "colour": "red"}},
                          "victorian", "tower")
        self.assertFalse(bp["masses"][0].get("open"))
        self.assertEqual([m["id"] for m in bp["masses"]], ["p0"])
        self.assertEqual(self.kinds(bp), ["tank"])

    def test_the_new_roof_words(self):
        for word, want in (("barrel", ("barrel", "round", 0)), ("clipped_gable", ("gable", "round", 2)),
                           ("butterfly", ("butterfly", "round", 0))):
            f = self.form()
            f["parts"][0]["roof"] = word
            r = self.compose(f)["masses"][0]["roof"]
            self.assertEqual((r["type"], r.get("profile", "round"), r.get("clip", 0)), want, word)
        f = self.form()
        f["parts"][0]["roof"] = "onion_dome"                     # a main block's dome is a dome on a flat roof
        bp = self.compose(f, "baroque", "church")
        self.assertEqual([d.get("profile") for d in bp["features"] if d["kind"] == "dome"], ["onion"])

    def test_an_onion_tower_top(self):
        form = {"parts": [{"part": "main", "storeys": 2, "roof": "gable"},
                          {"part": "tower", "storeys": 5, "roof": "flat", "roof_seen": {"tower_top": "onion"}}]}
        r = self.compose(form, "baroque", "church")["masses"][1]["roof"]
        self.assertEqual((r["type"], r["profile"]), ("dome", "onion"))


class Drawing(unittest.TestCase):
    """The outlines traced on a photo: cleaned up, and put on a build through its camera."""
    CAM = {"yaw": 0.0, "eye": 0.15, "dist": 2.5, "tilt": 0.5}

    def bp(self, w=21, storeys=2, **more):
        return load({"materials": {"wall": "smooth_quartz"},
                     "masses": [{"id": "main", "x": 0, "z": 0, "w": w, "d": 11, "y": 0, "storeys": storeys, "storey_h": 5,
                                 "roof": {"type": "gable", "ridge": "x", "pitch": 0.5, "overhang": 1}}], **more})

    def item(self, bp, kind, u0, u1, j0, j1, **more):
        """An outline that covers u0-u1, rows j0-j1 of the front wall."""
        from blueprint.facade import _on_plane, _rays
        b, m = build(bp), bp["masses"][0]
        ray = _rays([[0.0, 0.0, 1.0, 1.0]], b, self.CAM)[0]
        at = lambda s, t: _on_plane(ray(s, t), m, "south")       # noqa: E731
        (a0, r0), (a1, _), (_, r1) = at(0, 0)[:2], at(1, 0)[:2], at(0, 1)[:2]
        s = [(u - a0) / (a1 - a0) for u in (u0, u1)]
        t = [(j - r0) / (r1 - r0) for j in (j1, j0)]
        return {"kind": kind, "box": [s[0], t[0], s[1], t[1]], "colour": "", "lab": None, **more}

    def test_what_cannot_be_true_is_left_out(self):
        from blueprint.drawing import settle
        rgb, mask = np.full((100, 100, 3), 200, np.uint8), np.zeros((100, 100), bool)
        mask[20:90, 10:90] = True
        raw = {"walls": [{"box": [100, 200, 900, 900], "label": "wood siding, white, main wall"},
                         {"box": [400, 600, 500, 900], "label": "wood siding, white, door"}],      # the door itself
               "roofs": [], "ground": [{"box": [0, 900, 1000, 1000], "label": "lawn, green"}],
               "details": [{"box": [180, 400, 200, 500], "label": "shutter, black"},              # beside the window
                           {"box": [700, 400, 720, 500], "label": "shutter, black"}]}             # beside nothing
        got = settle(raw, [{"label": "window", "box": [205, 400, 300, 500]}, {"label": "door", "box": [400, 600, 500, 900]}],
                     rgb, mask)["items"]
        self.assertEqual(sorted(i["kind"] for i in got), ["lawn", "shutter", "wall"])

    def test_a_patch_of_brick_goes_where_it_is_drawn(self):
        from blueprint.front import draw_on
        bp = self.bp()
        whole = self.item(bp, "wall", 0, 21, 0, 10, material="wood_siding", colour="white", lab=[88, 0, 2])
        patch = self.item(bp, "wall", 12, 18, 0, 5, material="brick", colour="red", lab=[40, 25, 18])
        got = build(draw_on(bp, [whole, patch], self.CAM)[0])
        self.assertIn("brick", cell(got, 15, 3, 10)[1])
        self.assertNotIn("brick", cell(got, 5, 3, 10)[1])
        self.assertNotIn("brick", cell(got, 15, 8, 10)[1])

    def test_shutters_only_where_drawn_and_a_pair_has_outer_ones(self):
        from blueprint.front import draw_on
        win = [{"mass": "main", "side": "south", "kind": "window", "u": u, "y": 6, "w": w, "h": 3}
               for u, w in ((3, 2), (6, 2), (12, 2), (16, 2))]
        bp = self.bp(openings=win)
        drawn = [self.item(bp, "shutter", 2, 3, 6, 9, colour="black"), self.item(bp, "shutter", 8, 9, 6, 9, colour="black")]
        got = {o["u"]: o["shutters"] for o in draw_on(bp, drawn, self.CAM)[0]["openings"]}
        self.assertEqual(got, {3: "left", 6: "right", 12: False, 16: False})

    def test_a_drawn_gable_is_added_once(self):
        from blueprint.front import add_gables
        bp = self.bp()
        gable = self.item(bp, "gable", 5, 14, 10, 14)
        more, n = add_gables(bp, [gable], self.CAM)
        self.assertEqual((n, len(more["masses"])), (1, 2))
        build(more)
        self.assertEqual(add_gables(more, [gable], self.CAM)[1], 0)

    def test_a_porch_keeps_its_posts_unless_a_small_one_is_drawn(self):
        from blueprint.front import draw_on
        bp = self.bp(features=[{"kind": "porch", "mass": "main", "side": "south", "u": 0, "w": 21, "depth": 3, "height": 5}])
        porch = lambda *items: [f for f in draw_on(bp, list(items), self.CAM)[0]["features"] if f["kind"] == "porch"]  # noqa: E731
        wide, = porch(self.item(bp, "porch_roof", 1, 20, 5, 6))
        self.assertGreaterEqual(wide["w"], 17)
        self.assertTrue(wide.get("deck", True))
        small, = porch(self.item(bp, "porch_roof", 8, 13, 5, 6))
        self.assertLessEqual(small["w"], 6)
        self.assertTrue(small.get("deck", True))

    def test_no_gable_over_an_entrance_that_has_one_or_small_on_a_flat_roof(self):
        from blueprint.front import add_gables
        bp = self.bp(features=[{"kind": "portico", "mass": "main", "side": "south", "u": 5, "w": 9, "depth": 3, "height": 9}])
        self.assertEqual(add_gables(bp, [self.item(bp, "gable", 5, 14, 10, 14)], self.CAM)[1], 0)
        flat = self.bp()
        flat["masses"][0]["roof"] = {"type": "flat"}
        flat = load(flat)
        self.assertEqual(add_gables(flat, [self.item(flat, "gable", 5, 12, 10, 13)], self.CAM)[1], 0)

    def test_the_colour_of_a_wall_in_glare_and_of_brick_called_brick(self):
        from blueprint.front import _block
        from blueprint.materials import block_lab
        pink = block_lab(_block([{"material": "wood_siding", "colour": "pink"}], {"lab": [88, 1.3, 5]}, None, "stone"))
        self.assertGreater(pink[1], 8)
        yellow = block_lab(_block([{"material": "brick", "colour": "brick"}], {"lab": [74, 8, 33]}, None, "stone"))
        self.assertGreater(yellow[0], 60)
        self.assertGreater(yellow[2], yellow[1] + 8)

    def test_outlines_that_do_harm_are_left_out(self):
        from unittest import mock
        from blueprint import refine
        ctx = {"items": [{"kind": "wall"}, {"kind": "post"}, {"kind": "lawn"}]}
        def score(state, c):
            got = 0.5 - 0.1 * any(i["kind"] == "post" for i in c["items"])
            return {"scores": {"outline": (got, "")}, "state": state, "measured": got}
        with mock.patch.object(refine, "evaluate", score):
            got = refine.without_poor(score({}, ctx), ctx, lambda *a: None)
        self.assertEqual([i["kind"] for i in ctx["items"]], ["wall", "lawn"])
        self.assertEqual((got["measured"], ctx["left_out"]), (0.5, ["porches"]))

    def test_a_porch_set_back_under_the_storey_above(self):
        bp = self.bp()
        bp["masses"][0]["recess"] = {"u": 10, "w": 8, "d": 2, "h": 5, "posts": [17]}
        b = build(load(bp))
        self.assertEqual(cell(b, 13, 2, 10)[0], "air")                     # open in front
        self.assertNotEqual(cell(b, 13, 2, 8)[0], "air")                   # the wall two blocks behind
        self.assertNotEqual(cell(b, 13, 7, 10)[0], "air")                  # the storey above stays
        self.assertNotEqual(cell(b, 17, 2, 10)[0], "air")                  # on its post

    def test_the_ground_keeps_the_doors_clear(self):
        from blueprint.front import ground
        bp = self.bp(openings=[{"mass": "main", "side": "south", "kind": "garage", "u": 2, "y": 0, "w": 5, "h": 4},
                               {"mass": "main", "side": "south", "kind": "door", "u": 12, "y": 0, "w": 1, "h": 2}])
        items = [self.item(bp, "lawn", 0, 21, -3, 0), self.item(bp, "drive", 1, 8, -3, 0, colour="grey"),
                 self.item(bp, "path", 12, 13, -3, 0, colour="grey"), self.item(bp, "bush", 11, 14, 0, 2, colour="green"),
                 self.item(bp, "bush", 16, 19, 0, 2, colour="green")]
        site = ground(bp, items, self.CAM)["site"]
        self.assertEqual([q["x"] for q in site["bushes"]], [17])           # none before the door
        self.assertEqual(site["ground"][0]["material"], "grass_block")
        b = build(ground(bp, items, self.CAM))
        self.assertNotEqual(cell(b, 4, -1, 14)[1], "grass_block")          # the drive
        self.assertNotEqual(cell(b, 12, -1, 14)[1], "grass_block")         # the path
        self.assertEqual(cell(b, 9, -1, 14)[1], "grass_block")
        self.assertEqual(ground(bp, [], self.CAM), bp)                     # nothing drawn, no ground

    def test_tall_doors_and_garage_lights(self):
        b = build(self.bp(openings=[
            {"mass": "main", "side": "south", "kind": "garage", "u": 2, "y": 0, "w": 5, "h": 4, "frame": "top", "lights": True},
            {"mass": "main", "side": "south", "kind": "door", "u": 12, "y": 0, "w": 1, "h": 4}]))
        self.assertIn("glass", cell(b, 4, 2, 9)[1])
        self.assertNotIn("glass", cell(b, 4, 0, 9)[1])
        self.assertNotEqual(cell(b, 1, 1, 10)[1], cell(b, 4, 4, 10)[1])    # a lintel, no side posts


class PhotoPlaces(unittest.TestCase):
    """Windows, chimneys and wall colours where the photo has them, although the build's walls are not quite its walls."""
    CAM = Drawing.CAM

    def bp(self, **more):
        return load({"materials": {"wall": "bricks"},
                     "masses": [{"id": "p0", "x": 0, "z": 0, "w": 21, "d": 11, "y": 0, "storeys": 2, "storey_h": 5,
                                 "roof": {"type": "gable", "ridge": "x", "pitch": 0.5, "overhang": 1}}], **more})

    def test_a_box_keeps_its_place_on_the_outlined_wall(self):
        from blueprint.facade import aligned
        bp = self.bp()
        b, wall = build(bp), Drawing.item(self, bp, "wall", 0, 21, 0, 10)["box"]
        photo = [wall[0], wall[1] + 0.1, wall[2] - 0.1, wall[3]]             # the photo's wall: lower and narrower
        move = aligned(bp, b, self.CAM, [photo])
        np.testing.assert_allclose(move(photo), wall, atol=0.03)
        half = [photo[0], photo[1], (photo[0] + photo[2]) / 2, photo[3]]
        self.assertAlmostEqual(move(half)[2], (wall[0] + wall[2]) / 2, delta=0.03)
        small = [0.4, 0.6, 0.5, 0.7]
        got = move(small, False)                                             # an opening keeps about its size
        self.assertLess(abs((got[3] - got[1]) / 0.1 - 1), 0.16)
        self.assertEqual(aligned(bp, b, self.CAM, None)(small), small)
        self.assertEqual(aligned(bp, b, self.CAM, [[0.0, 0.9, 0.1, 1.0]])(small), small)     # not the same wall

    def test_windows_stand_in_the_photos_rows(self):
        from blueprint.facade import _floors_under, _gable_rows, _rows_of
        m = self.bp()["masses"][0]
        rows = _rows_of([(1.2, 3.9, 0), (0.8, 4.1, 1), (6.3, 8.8, 2), (5.8, 9.1, 3)], m, [])
        self.assertEqual([sorted(r[2]) for r in rows], [[0, 1], [2, 3]])
        self.assertGreaterEqual(rows[1][0], rows[0][0] + rows[0][1] + 1)     # wall between them
        floors = _floors_under(m, rows)
        self.assertEqual(floors[0], 0)
        self.assertTrue(all(not y <= f < y + h for f in floors for y, h, _ in rows))
        self.assertEqual(_floors_under(m, [[4, 3, [0]]]), [0])               # high over a plinth: no floor below it
        self.assertEqual(_rows_of([(1.0, 3.0, 0)], m, [[2, 2, [9]]])[0][:2], [2, 2])         # a side wall follows the front
        up = _gable_rows([(12, 14, 0, 18), (12.4, 14.6, 1, 18), (12, 14, 2, 11)], m)
        self.assertEqual(up[0], up[1])
        self.assertIsNone(up[2])                                             # no room under the slope

    def test_chimneys_and_dormers_looked_at_close_up(self):
        from blueprint.arbiter import apply, standing
        from blueprint.front import draw_on
        thing = lambda x, votes, said=None: {"box": [x, 0.05, x + 0.05, 0.2], "said": said, "votes": votes,      # noqa: E731
                                             "is": votes[0] if votes[0] == votes[1] else None}
        things = [thing(0.1, ["gable", "gable"]), thing(0.4, ["chimney", "chimney"]), thing(0.7, ["wall", "other"], "chimney")]
        self.assertEqual(standing(things, "chimney", 0), [things[1]["box"]])
        dark = [thing(0.1, ["gable", "gable"], "chimney"), thing(0.7, ["other", "other"], "chimney")]
        self.assertEqual(len(standing(dark, "chimney", 2)), 2)               # two readings of three have both
        self.assertEqual(standing(dark, "chimney", 0), [])
        read = {"form": {"parts": [], "dormers": 2, "chimneys": 0}}
        traced = [{"kind": "dormer", "box": [0.1, 0.1, 0.2, 0.2]}, {"kind": "wall", "box": [0, 0, 1, 1]}]
        now = apply({"rooftop": things}, read, [], [], traced)
        self.assertEqual([i["kind"] for i in now["items"]], ["wall", "chimney"])
        self.assertEqual((now["read"]["form"]["dormers"], now["read"]["form"]["chimneys"]), (0, 1))
        wide = [thing(0.4, ["dormer", "dormer"], "chimney")]
        self.assertEqual(standing(wide, "dormer", 0), [])                    # the description has a chimney, no dormer
        self.assertEqual(len(standing(wide, "chimney", 1)), 1)
        gables = [{"kind": "gable", "box": [0.4, 0.06, 0.45, 0.2]}, {"kind": "gable", "box": [0.2, 0.0, 0.8, 0.5]}]
        real = {"form": {"parts": [], "dormers": 1, "chimneys": 0}}
        now = apply({"rooftop": [thing(0.4, ["dormer", "dormer"], "dormer")]}, real, [], [], gables)
        self.assertEqual([(i["kind"], i["box"][0]) for i in now["items"]], [("gable", 0.2), ("dormer", 0.4)])
        self.assertEqual(apply({}, read, [], [], traced)["items"], traced)   # not asked: as traced
        bp = self.bp()
        drawn = [Drawing.item(self, bp, "chimney", 15, 17, 12, 18, sure=True), Drawing.item(self, bp, "dormer", 4, 8, 10, 14, sure=True)]
        got = {f["kind"]: f for f in draw_on(bp, drawn, self.CAM)[0]["features"]}
        self.assertEqual(set(got), {"chimney", "dormer"})
        self.assertGreater(got["chimney"]["x"], 11)
        self.assertLess(got["dormer"]["u"], 9)

    def test_a_shaded_stretch_is_the_same_wall(self):
        from blueprint.front import _one
        from blueprint.refine import same_walls
        lit = {"material": "brick", "colour": "red", "lab": [55, 30, 20]}
        self.assertTrue(_one(dict(lit, colour="brick", lab=[20, 5, 5]), lit))         # no colour given: shade
        self.assertFalse(_one(dict(lit, material="stone", colour="grey", lab=[55, 0, 0]), lit))
        read = {"form": {"wall": {"material": "brick", "colour": "red"}, "parts": [{"part": "main"}]},
                "looks": {"parts": [{"wall": {"material": "stone", "colour": "grey"}}]}}
        block = {"block": "main", "wall": [0, 0, 1, 1], "at": [0, 0, 1, 1]}
        same_walls(read, [block], [{"kind": "wall", "material": "stone", "box": [0, 0, 1, 1]}])
        self.assertEqual(read["looks"]["parts"][0]["wall"]["material"], "stone")      # the outlines agree with the look
        same_walls(read, [block], [{"kind": "wall", "material": "brick", "box": [0, 0, 1, 1]}])
        self.assertEqual(read["looks"]["parts"][0]["wall"]["material"], "brick")

    def test_a_wall_in_deep_shade_has_no_colour_of_its_own(self):
        from blueprint.front import _shaded
        self.assertTrue(_shaded({"lab": [10, 2, 5]}, {"lab": [60, 0, 0]}))
        self.assertFalse(_shaded({"lab": [30, 2, 5]}, {"lab": [60, 0, 0]}))
        self.assertFalse(_shaded({"lab": [10, 2, 5]}, {"lab": [20, 0, 0]}))      # the building is dark
        self.assertFalse(_shaded({}, {"lab": [60, 0, 0]}))

    def test_a_chimney_stands_on_the_roof_and_not_on_the_one_it_replaces(self):
        from blueprint.front import draw_on
        tops = []
        for old in ([], [{"kind": "chimney", "x": 15, "z": 4, "w": 2, "d": 2, "top": 24}]):
            bp = self.bp(features=old)
            drawn = [Drawing.item(self, bp, "chimney", 15, 17, 12, 18, sure=True)]
            tops += [f["top"] for f in draw_on(bp, drawn, self.CAM)[0]["features"] if f["kind"] == "chimney"]
        self.assertEqual(len(tops), 2)
        self.assertEqual(tops[0], tops[1])

    def test_no_window_above_a_wall_without_a_gable(self):
        from blueprint.facade import place_openings
        from blueprint.build import wall_rows
        for roof in ("spire", "cone", "pyramid", "hip"):
            bp = load({"materials": {"wall": "bricks"}, "masses": [{"id": "p0", "x": 0, "z": 0, "w": 11, "d": 11, "y": 0, "storeys": 3,
                                                                    "storey_h": 5, "roof": {"type": roof, "pitch": 2.0, "overhang": 1}}]})
            rows = wall_rows(bp["masses"][0])
            for low, high in ((-2, 1), (-1, 3), (0, 3)):
                box = Drawing.item(self, bp, "wall", 4, 7, rows + low, rows + high)["box"]
                got, _ = place_openings(bp, [{"label": "window", "box": box}], self.CAM)
                self.assertTrue(all(o["y"] + o["h"] <= rows for o in got["openings"] if o["kind"] == "window"), roof)

    def test_a_box_given_twice_is_one_opening(self):
        from blueprint.facade import once
        box = lambda label, *b: {"label": label, "box": list(b)}      # noqa: E731
        kinds = lambda *q: [o["label"] for o in once(list(q), (1000, 1000))]      # noqa: E731
        self.assertEqual(kinds(box("door", 0, 0, 100, 100), box("garage_door", 0, 0, 100, 100)), ["garage_door"])
        self.assertEqual(kinds(box("garage_door", 0, 0, 40, 100), box("door", 0, 0, 40, 100)), ["door"])
        self.assertEqual(kinds(box("window", 0, 0, 40, 100), box("window", 1, 0, 40, 100)), ["window"])
        self.assertEqual(len(kinds(box("window", 0, 0, 40, 100), box("window", 30, 0, 70, 100))), 2)

    def test_a_lower_wall_all_along_the_front_goes_round_the_part(self):
        from blueprint.front import draw_on
        bp = self.bp(materials={"wall": "smooth_quartz"})
        rows = [Drawing.item(self, bp, "wall", 0, 21, 3, 10, material="stucco", colour="white", lab=[85, 0, 0]),
                Drawing.item(self, bp, "wall", 0, 21, 0, 3, material="brick", colour="red", lab=[40, 30, 20])]
        m = draw_on(bp, rows, self.CAM)[0]["masses"][0]
        self.assertTrue(m["lower_wall"] and 2 < m["lower_wall"]["rows"] < 6)

    def test_stepped_gables_the_description_names(self):
        from blueprint.refine import STEPPED
        self.assertTrue(STEPPED.search("a distinctive crow-stepped gable") and STEPPED.search("Stepped Gable roof"))
        self.assertFalse(STEPPED.search("there is no stepped gable"))

    def test_which_way_a_roof_runs_in_3d(self):
        from blueprint.arbiter import _measured
        from blueprint.measure import roof_ways
        v, u = np.mgrid[0:200, 0:260].astype(float)
        see = np.ones((200, 260), bool)
        blocks = [{"block": "main", "wall": [0.1, 0.6, 0.9, 0.95], "top": [0.1, 0.2, 0.9, 0.6], "span": [0.1, 0.9], "roof": "gable end"}]
        x, y = (u - 130) / 20, (v - 100) / 20                                # y down, z away from the camera
        for depth, way in ((10 + np.maximum(0, 1 - y), "x"), (np.full_like(x, 10.0), "z")):
            view = {"pts": np.stack([x, y, depth], -1), "mask": see, "cam2world": np.eye(4)}
            got = roof_ways(view, see, np.array([0.0, -1.0, 0.0]), blocks)
            self.assertEqual(got[0]["way"], way)
        parts = [{"part": "main", "roof_seen": {"front_top": "triangle"}}]
        self.assertEqual([w["is"] for w in _measured([], blocks, parts, [{"way": "x"}])], ["x"])
        self.assertEqual(_measured([], blocks, parts, [{"way": "z"}]), [])   # an upright surface alone proves nothing


class Outlined(unittest.TestCase):
    """The building's blocks and porches as outlined on the photo (`massing`, `porches`)."""

    MASK = np.ones((100, 200), bool)

    @staticmethod
    def block(wall, roof, kind="main", top="slope to the camera", storeys=1):
        import json
        return json.dumps({"wall_2d": wall, "roof_2d": roof, "block": kind, "roof": top, "storeys": storeys})

    def test_a_block_cut_into_storeys_is_one(self):
        from blueprint.massing import settle
        got = settle(self.block([400, 500, 900, 900], [400, 490, 900, 500]) + self.block([400, 200, 900, 500], [400, 100, 900, 200],
                                                                                        storeys=2), self.MASK)
        self.assertEqual([(b["storeys"], b["wall"]) for b in got], [(2, [0.4, 0.2, 0.9, 0.9])])

    def test_numbers_in_quotes_cut_off_answers_and_neighbours(self):
        from blueprint.massing import settle
        mask = self.MASK.copy()
        mask[:, 140:] = False
        text = self.block(["100", "300", "600", "900"], ["100", "200", "600", "300"]) + self.block([750, 300, 990, 900], None) + '{"wall_2d": [1'
        self.assertEqual([b["wall"] for b in settle(text, mask)], [[0.1, 0.3, 0.6, 0.9]])

    def test_a_tower_stays_and_a_cupola_goes(self):
        from blueprint.massing import settle
        church = self.block([200, 500, 700, 900], [200, 400, 700, 500])
        got = settle(church + self.block([240, 200, 370, 600], [280, 0, 340, 200], "tower", "spire", 4), self.MASK)
        self.assertEqual([b["block"] for b in got], ["tower", "main"])
        self.assertGreater(got[0]["wall"][3], 0.8)                          # it stands on the ground
        got = settle(church + self.block([400, 330, 480, 400], [400, 300, 480, 330], "tower", "pyramid"), self.MASK)
        self.assertEqual([b["block"] for b in got], ["main"])

    def test_the_parts_take_the_outlines_sizes(self):
        from blueprint.massing import outlined, settle
        form = {"parts": [{"part": "main", "width_m": 20, "depth_m": 8, "eave_m": 6, "storeys": 2, "roof": "gable", "pitch_deg": 45}]}
        blocks = settle(self.block([0, 600, 500, 900], [0, 500, 500, 600]) + self.block(
            [500, 300, 1000, 900], [500, 200, 1000, 300], "wing", "gable end to the camera", 2), self.MASK)
        got = outlined(form, blocks, 2.0)["parts"]
        self.assertEqual([(p["width_m"], p["eave_m"], p["storeys"], p["from"]) for p in got], [(10.0, 3.0, 1, 0), (10.0, 6.0, 2, 0)])
        self.assertLess(got[1]["pitch_deg"], 30)                            # as low as it is outlined
        self.assertIsNone(outlined(form, [], 2.0))

    def test_a_roof_outlined_as_wall_too_ends_the_wall_at_the_eave(self):
        from blueprint.massing import settle
        got = lambda *a: settle(self.block(*a), self.MASK)[0]["wall"]      # noqa: E731
        self.assertEqual(got([200, 200, 800, 900], [200, 100, 800, 500], "main", "gable end to the camera"), [0.2, 0.5, 0.8, 0.9])
        self.assertEqual(got([200, 200, 800, 900], [200, 200, 800, 400], "main", "hip"), [0.2, 0.4, 0.8, 0.9])
        self.assertAlmostEqual(got([300, 300, 700, 900], [100, 100, 900, 700], "main", "gable end to the camera")[1], 0.4)      # wide eaves
        for roof, top in (([200, 100, 800, 400], "hip"), ([200, 200, 800, 400], "flat"), ([200, 100, 800, 220], "gable end to the camera")):
            self.assertEqual(got([200, 200, 800, 900], roof, "main", top), [0.2, 0.2, 0.8, 0.9])

    def test_a_wall_behind_a_porch_goes_down_to_the_ground(self):
        from blueprint.massing import to_ground
        wall = lambda porch, doors=(): to_ground([{"wall": [0.2, 0.2, 0.8, 0.5]}], [porch], list(doors), 0.95)[0]["wall"][3]      # noqa: E731
        self.assertEqual(wall([0.1, 0.5, 0.9, 0.9]), 0.9)
        self.assertEqual(wall([0.1, 0.5, 0.9, 1.0]), 0.95)                  # not below the building
        self.assertEqual(wall([0.1, 0.5, 0.9, 0.9], [[0.4, 0.6, 0.5, 0.8]]), 0.8)      # the steps come further down than the wall
        self.assertEqual(wall([0.2, 0.5, 0.4, 0.9]), 0.5)                   # a small porch hides little of it
        self.assertEqual(wall([0.1, 0.7, 0.9, 0.9]), 0.5)                   # not under this wall

    def test_an_arcades_arches_stand_where_they_are_outlined(self):
        from blueprint import porches
        from blueprint.compose import compose
        bp = load(compose({"parts": [{"part": "main", "storeys": 2, "width_m": 24, "roof": "flat"}], "arcade": True}))
        arches = lambda q: [o for o in q["openings"] if o["kind"] == "arch"]      # noqa: E731
        self.assertGreater(len(arches(bp)), 2)
        item = {"what": "veranda", "held": "arches", "supports": 3, "rail": "none", "roofed": True, "colour": "white", "box": [0.0, 0.6, 0.5, 1.0]}
        got = dict(bp, features=list(bp["features"]), openings=list(bp["openings"]), materials=dict(bp["materials"]))
        porches.put(got, build(bp), [item], {"yaw": 0.0, "eye": 0.3, "dist": 4.0, "tilt": 1.0}, {}, [[0.0, 0.3, 1.0, 1.0]])
        self.assertEqual(len(arches(got)), 2)                               # as many as stand between three supports
        self.assertLess(max(o["u"] + o["w"] for o in arches(got)), 0.7 * bp["masses"][0]["w"])
        self.assertFalse([f for f in got["features"] if f["kind"] == "porch"])      # cut in the wall, no porch before it
        build(load(got))

    def test_a_tower_behind_the_front_leaves_the_front_whole(self):
        from blueprint.compose import compose
        from blueprint.massing import outlined, settle
        blocks = settle(self.block([200, 500, 700, 950], [200, 300, 700, 500], "main", "gable end to the camera", 3)
                        + self.block([500, 150, 700, 600], [500, 50, 700, 150], "tower", "spire", 5), self.MASK)
        form = {"parts": [{"part": "main", "width_m": 18, "depth_m": 15, "eave_m": 9, "storeys": 3, "roof": "gable"},
                          {"part": "tower", "width_m": 8, "depth_m": 8, "eave_m": 15, "storeys": 5, "roof": "pyramid"}]}
        main, tower = load(compose(outlined(form, blocks, 1.0)))["masses"][:2]
        self.assertGreater(main["w"], 1.8 * tower["w"])
        self.assertGreaterEqual(tower["x"], main["x"])
        self.assertLessEqual(tower["x"] + tower["w"], main["x"] + main["w"])
        self.assertLess(tower["z"] + tower["d"], main["z"] + main["d"])     # set back from the front
        beside = settle(self.block([200, 500, 500, 950], [200, 300, 500, 500]) + self.block(
            [500, 150, 700, 950], [500, 50, 700, 150], "tower", "spire", 5), self.MASK)
        self.assertFalse(any("within" in b for b in beside))

    def test_a_portico_where_it_is_outlined(self):
        from blueprint.porches import _portico
        m = {"id": "p0", "w": 30, "roof": {"type": "gable", "ridge": "z"}}
        at = lambda u0, u1, n=6, m=m: (lambda q: (_portico(q, m, u0, u1, n), q["features"][0])[1])(      # noqa: E731
            {"features": [{"kind": "portico", "mass": "p0", "side": "south", "u": 8, "w": 14, "columns": 4, "thick": 1}]})
        self.assertEqual([at(2, 28)[k] for k in ("u", "w", "columns")], [0, 30, 6])      # the gable is its pediment
        self.assertEqual([at(5, 20)[k] for k in ("u", "w")], [5, 15])
        self.assertEqual([at(24, 30)[k] for k in ("u", "w")], [8, 14])      # another porch, off to a side
        self.assertEqual(at(8, 14, 9)["columns"], 3)                        # room between them

    def test_one_porch_along_two_parts_has_one_row_of_posts(self):
        from blueprint import porches
        from blueprint.compose import compose
        bp = load(compose({"parts": [{"part": "main", "storeys": 2, "width_m": 12, "roof": "hip"},
                                     {"part": "wing", "storeys": 2, "width_m": 12, "roof": "hip"}]}))
        item = {"what": "porch", "held": "columns", "supports": 5, "rail": "none", "roofed": True, "colour": "white", "box": [0.0, 0.7, 1.0, 1.0]}
        got = dict(bp, features=[dict(f) for f in bp["features"]], materials=dict(bp["materials"]))
        porches.put(got, build(bp), [item], {"yaw": 0.0, "eye": 0.3, "dist": 4.0, "tilt": 1.0}, {})
        left = {m["id"]: m["x"] for m in bp["masses"]}
        new = [f for f in got["features"] if f["kind"] == "porch"]
        self.assertEqual(len(new), 2)
        self.assertEqual(sum(len(f["posts"]) for f in new), 5)
        at = sorted(left[f["mass"]] + p for f in new for p in f["posts"])
        self.assertGreater(min(b - a for a, b in zip(at, at[1:])), 2)
        build(load(got))

    def test_porches_as_outlined(self):
        from blueprint import porches
        from blueprint.compose import compose
        bp = load(compose({"parts": [{"part": "main", "storeys": 2, "roof": "gable"}], "porch": "front"}))
        cam = {"yaw": 0.0, "eye": 0.3, "dist": 4.0, "tilt": 1.0}
        item = {"what": "porch", "held": "arches", "supports": 3, "rail": "none", "roofed": True, "colour": "white", "box": [0.0, 0.6, 0.5, 1.0]}
        got = dict(bp, features=[dict(f) for f in bp["features"]], materials=dict(bp["materials"]))
        porches.put(got, build(bp), [item], cam, {}, [[0.0, 0.3, 1.0, 1.0]])
        new = [f for f in got["features"] if f["kind"] == "porch"]
        self.assertEqual([(f["support"], len(f["posts"]), f["rail"]) for f in new], [("arches", 3, "none")])
        self.assertLess(new[0]["w"], 0.7 * bp["masses"][0]["w"])            # not the whole front
        self.assertEqual(got["materials"]["railing"], "pale_oak_planks")
        b = build(load(got))
        self.assertEqual(len(porches.seen(load(got), b, cam)), 1)
        gone = dict(bp, features=list(bp["features"]), materials=dict(bp["materials"]))
        porches.put(gone, build(bp), [], cam, {"porch": False, "veranda": False})
        self.assertFalse([f for f in gone["features"] if f["kind"] == "porch"])      # neither outlined nor said

    def test_colours_named_as_often_as_each_other_are_settled_the_same_way_every_time(self):
        from blueprint import porches
        porch = lambda colour, x1: {"what": "porch", "colour": colour, "box": [0.0, 0.5, x1, 1.0]}       # noqa: E731
        for a, b in ((0.3, 0.9), (0.9, 0.3)):                                # the wider porch's
            bp = {"masses": [{"id": "p0"}], "materials": {}}
            porches._paint(bp, [porch("white", a), porch("brown", b)], None)
            self.assertEqual(bp["materials"]["railing"] == "pale_oak_planks", a > b)

    def test_supports_and_painted_shutters(self):
        from blueprint.compose import compose
        base = compose({"parts": [{"part": "main", "storeys": 2, "roof": "gable"}]})
        for support in ("posts", "pillars", "columns", "arches", "brackets"):
            f = {"kind": "balcony", "mass": base["masses"][0]["id"], "side": "south", "u": 1, "w": 7, "y": 5, "depth": 2,
                 "support": support, "posts": [1, 7]}
            self.assertTrue(build(load(dict(base, features=[f])))["shape"].any())
        win = [dict(o, shutters=True) for o in base["openings"] if o["kind"] == "window" and o["side"] == "south"][:1]
        b = build(load(dict(base, openings=win, materials=dict(base["materials"], shutter="polished_andesite"))))
        m, o = base["masses"][0], win[0]
        self.assertEqual(cell(b, m["x"] + o["u"] - 1, m["y"] + o["y"], m["z"] + m["d"] - 1)[1], "polished_andesite")

    def test_a_missing_porch_and_a_bright_roof_count(self):
        from blueprint import materials, score
        self.assertEqual(score.covered([[0, 0.5, 0.5, 1]], [[0, 0.5, 0.5, 1]]), 1.0)
        self.assertEqual(score.covered([[0, 0.5, 0.5, 1]], []), 0.0)
        self.assertGreater(materials.colour_target("brown", (78, 6, 14), True)[0], materials.colour_target("brown", (78, 6, 14))[0] + 8)
