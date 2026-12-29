"""File-level check: core result -> wrapper encoder -> .bin bytes -> reader -> order_check.

Run: python -I tools/order_check/test_roundtrip.py
Needs the built tool (cargo build --release in tools/order_check) and the darkbsp package.
"""
import gzip
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(REPO, "addon", "dark_bin"), os.path.join(REPO, "core", "python")]

import bin2json  # noqa: E402
import bin_look  # noqa: E402
import bsp_adapter  # noqa: E402
import bsp_encode  # noqa: E402

TOOL = os.path.join(HERE, "target", "release", "order_check" + (".exe" if os.name == "nt" else ""))
FIXTURES = os.path.join(REPO, "tests", "fixtures")


def ir(name):
    with gzip.open(os.path.join(FIXTURES, "ir", name + ".none.json.gz"), "rb") as g:
        return json.loads(g.read())


def check(model, *args):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "model.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(model, f)
        p = subprocess.run([TOOL, path, *args], capture_output=True, text=True)
    return p.returncode, p.stdout


@unittest.skipUnless(os.path.exists(TOOL), "build tools/order_check first")
class RoundTrip(unittest.TestCase):
    def test_a_written_greedy_tree_is_correct_at_file_level(self):
        # subobjects: its knob sticks through its door, so 4 pairs of the two have no right
        # order. The file-level check must find exactly what the core's self-check found.
        for name, across in (("crossing_planes", 0), ("cyclic_quads", 0), ("nested_glass_boxes", 0), ("mixed", 0),
                             ("foliage_cluster", 0), ("features", 0), ("subobjects", 4)):
            with self.subTest(model=name):
                model_ir = ir(name)
                res, rep = bsp_adapter.build(model_ir, mode="full", strategy="greedy")
                self.assertTrue(rep["ok"], rep["errors"])
                self.assertEqual((rep["self_check"]["hard"], rep["self_check"]["cross_subobject"]), (0, across))
                model = bin2json.convert(bsp_encode.encode(model_ir, res))
                self.assertEqual(len(model["polygons"]), rep["counts"]["polys_out"])
                self.assertEqual(len(model["subobj_node"]), len(model_ir["subobjects"]))
                self.assertEqual([s["parent"] for s in model["subobjects"]],
                                 [-1 if s["parent"] is None else s["parent"] for s in model_ir["subobjects"]])
                code, text = check(model)
                self.assertEqual(code, 1 if across else 0, text)
                self.assertIn(f"hard {across} ", text)
                self.assertIn(f"across subobjects {across}", text)
                self.assertIn("structure 0", text)

    def test_the_old_layout_with_the_child_drawn_last_fails_at_file_level(self):
        with open(os.path.join(FIXTURES, "features.none.bin"), "rb") as f:
            model = bin2json.convert(f.read())
        code, text = check(model)
        self.assertEqual(code, 1, text)
        self.assertNotIn("across subobjects 0", text)

    def test_the_file_is_wrong_under_another_child_order(self):
        model_ir = ir("crossing_planes")
        res, _ = bsp_adapter.build(model_ir, mode="full", strategy="greedy")
        code, text = check(bin2json.convert(bsp_encode.encode(model_ir, res)), "--front-first")
        self.assertEqual(code, 1, text)

    def test_an_old_exporter_file_converts_and_its_flat_list_fails(self):
        with open(os.path.join(FIXTURES, "crossing_planes.none.bin"), "rb") as f:
            model = bin2json.convert(f.read())
        self.assertEqual((len(model["polygons"]), model["poly_d_sign"]), (2, 1))
        code, text = check(model)
        self.assertEqual(code, 1, text)
        self.assertIn("structure 0", text)

    def test_the_ray_check_sees_a_wrong_order_in_a_file_and_none_in_a_right_one(self):
        # a file lists a face's vertices clockwise seen from its front; the rays must still hit
        def ray_errors(model):
            _, text = check(model, "--rays")
            return int(text.split("ray errors ")[1].split()[0])

        for name in ("crossing_planes", "foliage_cluster"):
            with self.subTest(model=name):
                with open(os.path.join(FIXTURES, name + ".none.bin"), "rb") as f:
                    self.assertGreater(ray_errors(bin2json.convert(f.read())), 0)
                model_ir = ir(name)
                res, _ = bsp_adapter.build(model_ir, mode="full", strategy="greedy")
                self.assertEqual(ray_errors(bin2json.convert(bsp_encode.encode(model_ir, res))), 0)


class Forks(unittest.TestCase):
    """Which split nodes with a child subobject directly behind them have a plane."""

    def planes(self, **change):
        with open(os.path.join(FIXTURES, "subobjects.none.bin"), "rb") as f:
            m = bin2json.binreader.read_bin(f.read())
        splits = [n for n in m["nodes"] if n["type"] == bin2json.binreader.NODE_SPLIT]
        self.assertTrue(splits)
        splits[-1].update(change)
        with unittest.mock.patch.object(bin2json.binreader, "read_bin", return_value=m):
            nodes = bin2json.convert(b"")["nodes"]
        return [n["plane"] for n in nodes if n["type"] == bin2json.binreader.NODE_SPLIT], m

    def test_our_fork_chain_has_no_plane(self):
        self.assertEqual({tuple(p) for p in self.planes()[0]}, {(0.0,) * 4})

    def test_a_real_plane_in_front_of_a_child_is_kept_as_bsp_exe_writes_it(self):
        planes, m = self.planes(d=0.5)
        self.assertEqual(planes[-1], [*m["normals"][0], 0.5])

    def test_a_plane_through_the_origin_with_faces_in_front_is_kept(self):
        with open(os.path.join(FIXTURES, "subobjects.none.bin"), "rb") as f:
            raw = next(n["offset"] for n in bin2json.binreader.read_bin(f.read())["nodes"] if n["type"] == bin2json.binreader.NODE_RAW)
        planes, m = self.planes(front=raw)
        self.assertEqual(planes[-1], [*m["normals"][0], 0.0])


class Look(unittest.TestCase):
    """bin_look.py: the node table, turned joints, the painter picture."""

    def setUp(self):
        self.model = bin_look.load(os.path.join(FIXTURES, "subobjects.none.bin"))

    def test_the_node_table_has_one_line_per_node(self):
        lines = bin_look.nodes(self.model)
        self.assertEqual(len(lines), len(self.model["nodes"]))
        self.assertTrue(lines[0].startswith("0 subobj a 0"), lines[0])

    def test_a_quarter_turn_about_x_sends_the_childs_y_axis_to_where_its_z_axis_was(self):
        before = self.model["subobjects"][1]["matrix"]
        after = bin_look.turned(self.model, [1.5707963267948966])["subobjects"][1]["matrix"]
        for r in range(3):
            self.assertAlmostEqual(after[4 * r + 1], before[4 * r + 2])
            self.assertAlmostEqual(after[4 * r + 2], -before[4 * r + 1])
            self.assertEqual((after[4 * r], after[4 * r + 3]), (before[4 * r], before[4 * r + 3]))
        self.assertEqual(bin_look.turned(self.model, [])["subobjects"], self.model["subobjects"])

    def test_the_picture_shows_the_root_and_a_child_and_later_faces_lie_on_top(self):
        rows = bin_look.paint(self.model, [3.0, -6.0, 4.0], 24)
        seen = {px for row in rows for px in row}
        self.assertEqual((len(rows), len(rows[0])), (24, 24))
        self.assertIn((225, 225, 225), seen)                              # background
        self.assertTrue(any(c[2] > c[0] for c in seen - {(225, 225, 225)}), seen)   # a root face
        self.assertTrue(any(c[0] > c[2] for c in seen), seen)             # a child face
        # the draw order holds front faces only, each once
        order = bin_look.draw_order(self.model, [3.0, -6.0, 4.0])
        self.assertEqual(len(order), len(set(order)))
        self.assertLess(len(order), len(self.model["polygons"]))

    def test_a_face_that_starts_with_three_corners_on_one_line_has_a_normal(self):
        pts = [[0, 0, 1], [1, 0, 1], [2, 0, 1], [2, 2, 1], [0, 2, 1]]
        self.assertEqual(bin_look.face_normal(pts), [0, 0, 1])
        self.assertEqual(bin_look.face_normal(pts[::-1]), [0, 0, -1])

    @unittest.skipUnless(os.path.exists(TOOL), "build tools/order_check first")
    def test_the_posed_check_at_rest_is_the_plain_check(self):
        code, out = check(self.model, "--rays")
        self.assertEqual(bin_look.check_pose(self.model, TOOL, [0.0]), out.strip().splitlines()[-1])

    @unittest.skipUnless(os.path.exists(TOOL), "build tools/order_check first")
    def test_every_pair_the_tool_counts_as_wrong_has_a_real_eye_position(self):
        # three quads in a ring that do not touch: the relaxed cut rule leaves all three whole
        model_ir = ir("cyclic_quads")
        for relaxed, pairs in ((None, 0), (bsp_adapter.RELAXED_STEPS[0], 3)):
            res, rep = bsp_adapter.build(model_ir, mode="full", strategy="greedy", relaxed=relaxed)
            self.assertEqual(rep["cut_rule"], 1.0 if relaxed else 0.0)
            model = bin2json.convert(bsp_encode.encode(model_ir, res))
            self.assertIn(f"wrong pairs {pairs} ", check(model, "--rays")[1])
            # 700000 eyes: without the rule for eyes on a split plane the strict tree shows 1 pair
            self.assertEqual(len(bin_look.wrong_pairs(model, 700000)), pairs)


if __name__ == "__main__":
    unittest.main()
