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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(REPO, "addon", "dark_bin"), os.path.join(REPO, "core", "python")]

import bin2json  # noqa: E402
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
        # subobjects: its knob sticks through its door, so 21 pairs of the two have no right
        # order. The file-level check must find exactly what the core's self-check found.
        for name, across in (("crossing_planes", 0), ("cyclic_quads", 0), ("nested_glass_boxes", 0), ("mixed", 0),
                             ("foliage_cluster", 0), ("features", 0), ("subobjects", 21)):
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


if __name__ == "__main__":
    unittest.main()
