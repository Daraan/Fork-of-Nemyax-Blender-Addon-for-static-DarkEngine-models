"""Tests of the `darkbsp` Python package (stdlib only):

    python core/tests/test_darkbsp.py            # whatever backend imports (native, else stub)
    python core/tests/test_darkbsp.py --stub     # force the pure-Python stub

They run against both backends. With the native module present they also compare it with the
stub (strategy "none" must give identical buffers).
"""

import dataclasses
import hashlib
import json
import math
import os
import struct
import sys
import unittest
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
MODELS = os.path.join(REPO, "tests", "models")
sys.path.insert(0, os.path.join(REPO, "core", "python"))

FORCE_STUB = "--stub" in sys.argv
if FORCE_STUB:
    sys.argv.remove("--stub")
    os.environ["DARKBSP_FORCE_STUB"] = "1"

import darkbsp  # noqa: E402
from darkbsp import _stub  # noqa: E402

ARRAYS = ("new_vertices", "new_vert_src", "new_vert_t", "new_vert_subobject", "poly_loop_start",
          "loop_vertex", "loop_corner", "poly_source", "poly_offset", "corner_src", "corner_t",
          "node_type", "node_offset", "node_a", "node_b", "node_plane", "node_plane_poly",
          "node_sphere", "node_list_start", "node_list", "node_before", "subobj_node")

# tests/fixtures/README.md, column "none": polygon-chunk bytes (polygons)
FIXTURE_BYTES = {
    "cube_opaque": (222, 6), "nested_glass_boxes": (444, 12), "crossing_planes": (74, 2),
    "cyclic_quads": (111, 3), "foliage_cluster": (1850, 50), "subobjects": (1554, 42),
    "mixed": (629, 17), "big_under": (65527, 1771), "big_over_total": (65564, 1772),
    "big_over_offset": (65601, 1773),
}


MOTION = {"none": 0, "rotate": 1, "slide": 2}


def load_model(name, joints=False):
    """tests/models/<name>.json -> darkbsp.Mesh (core.md 3.4, mapping from A's schema).
    `joints`: also pass each subobject's rotation and joint (subobj_basis, _motion, _range)."""
    with open(os.path.join(MODELS, name + ".json")) as f:
        m = json.load(f)
    b = dict(vertices=array("f"), poly_loop_start=array("I", [0]), loop_vertex=array("I"),
             poly_flags=array("B"), poly_subobject=array("I"), subobj_parent=array("i"),
             subobj_sphere=array("f"), subobj_anchor=array("f"))
    if joints:
        b.update(subobj_basis=array("f"), subobj_motion=array("B"), subobj_range=array("f"))
    base = 0
    for s, sub in enumerate(m["subobjects"]):
        vs = sub["vertices"]
        for v in vs:
            b["vertices"].extend(v)
        for p in sub["polygons"]:
            b["loop_vertex"].extend(base + i for i in p["v"])
            b["poly_loop_start"].append(len(b["loop_vertex"]))
            b["poly_flags"].append(darkbsp.FLAG_TRANSLUCENT if m["materials"][p["mat"]]["transparent"] else 0)
            b["poly_subobject"].append(s)
        b["subobj_parent"].append(-1 if sub["parent"] is None else sub["parent"])
        lo = [min(v[k] for v in vs) for k in range(3)]
        hi = [max(v[k] for v in vs) for k in range(3)]
        b["subobj_sphere"].extend([(lo[k] + hi[k]) / 2 for k in range(3)] + [math.dist(lo, hi) / 2])
        mat = sub["matrix"]
        b["subobj_anchor"].extend([mat[0][3], mat[1][3], mat[2][3]])
        if joints:
            b["subobj_basis"].extend(x for row in mat[:3] for x in row[:3])
            b["subobj_motion"].append(MOTION[sub["motion"]["type"]])
            b["subobj_range"].extend([sub["motion"]["min"], sub["motion"]["max"]])
        base += len(vs)
    return darkbsp.Mesh(**b)


def quad_mesh(quads, flags=None, planes=None, subobject=None, parents=(-1,)):
    """Mesh from a list of corner lists (each corner an (x, y, z))."""
    b = dict(vertices=array("f"), poly_loop_start=array("I", [0]), loop_vertex=array("I"),
             poly_flags=array("B"), poly_subobject=array("I"))
    for i, q in enumerate(quads):
        for c in q:
            b["loop_vertex"].append(len(b["vertices"]) // 3)
            b["vertices"].extend(c)
        b["poly_loop_start"].append(len(b["loop_vertex"]))
        b["poly_flags"].append(flags[i] if flags else darkbsp.FLAG_TRANSLUCENT)
        b["poly_subobject"].append(subobject[i] if subobject else 0)
    S = len(parents)
    return darkbsp.Mesh(subobj_parent=array("i", parents), subobj_sphere=array("f", [0, 0, 0, 1] * S),
                        subobj_anchor=array("f", [0, 0, 0] * S),
                        poly_planes=None if planes is None else array("f", [x for p in planes for x in p]),
                        **b)


SQUARE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]


def none(**kw):
    return darkbsp.Options(strategy="none", **kw)


def codes(entries):
    return {e["code"]: e["polys"] for e in entries}


class Backend(unittest.TestCase):
    def test_backend_is_named(self):
        self.assertIn(darkbsp.BACKEND, ("native", "stub"))
        if FORCE_STUB:
            self.assertEqual(darkbsp.BACKEND, "stub")
        self.assertIsInstance(darkbsp.version(), str)


class NoneStrategy(unittest.TestCase):
    def test_polygon_bytes_match_the_fixture_table(self):
        for name, (nbytes, npolys) in FIXTURE_BYTES.items():
            with self.subTest(model=name):
                r = darkbsp.build(load_model(name), none())
                rep = r.report
                self.assertTrue(rep["built"])
                self.assertEqual(rep["budgets"]["pgon_bytes"], nbytes)
                self.assertEqual(rep["counts"]["polys_out"], npolys)
                self.assertEqual(len(r.poly_source), npolys)
                fits = nbytes <= 65535
                self.assertEqual(rep["budgets"]["fits"], fits)
                self.assertEqual(rep["ok"], fits)
                self.assertEqual("PGON_BUDGET" in codes(rep["errors"]), not fits)

    def test_none_keeps_input_order_and_offsets_are_cumulative(self):
        r = darkbsp.build(load_model("mixed"), none())
        self.assertEqual(list(r.poly_source), list(range(17)))
        off = 0
        for q in range(17):
            self.assertEqual(r.poly_offset[q], off)
            off += 13 + 6 * (r.poly_loop_start[q + 1] - r.poly_loop_start[q])
        self.assertEqual(list(r.loop_corner), list(range(len(r.loop_corner))))
        self.assertEqual(len(r.new_vert_t), 0)

    def test_legacy_node_layout_per_subobject(self):
        m = load_model("subobjects")
        r = darkbsp.build(m, none())
        S = len(m.subobj_parent)
        kids = [[c for c in range(S) if m.subobj_parent[c] == s] for s in range(S)]
        self.assertEqual(len(r.subobj_node), S)
        size = {0: 19, 1: 31, 2: 23, 4: 3}
        off = 0
        for i, t in enumerate(r.node_type):  # offsets follow the node sizes of format.md
            self.assertEqual(r.node_offset[i], off)
            n = r.node_list_start[i + 1] - r.node_list_start[i]
            off += size[t] + 2 * n
        self.assertEqual(r.report["budgets"]["node_bytes"], off)
        for s in range(S):
            i = r.subobj_node[s]
            self.assertEqual((r.node_type[i], r.node_a[i]), (4, s))
            k = kids[s]
            if not k:
                self.assertEqual(r.node_type[i + 1], 0)
            elif len(k) == 1:
                self.assertEqual((r.node_type[i + 1], r.node_a[i + 1]), (2, r.subobj_node[k[0]]))
            else:  # fork chain: k-1 split rows with a zero plane; the first carries the list
                for j in range(len(k) - 1):
                    row = i + 1 + j
                    self.assertEqual(r.node_type[row], 1)
                    self.assertEqual(r.node_plane_poly[row], -1)
                    self.assertEqual(list(r.node_plane[4 * row:4 * row + 4]), [0.0] * 4)
                    self.assertEqual(r.node_a[row], r.subobj_node[k[j]])
                    last = j == len(k) - 2
                    self.assertEqual(r.node_b[row], r.subobj_node[k[-1]] if last else row + 1)
                    n = r.node_list_start[row + 1] - r.node_list_start[row]
                    self.assertEqual(n > 0, j == 0)
                    self.assertEqual(r.node_before[row], n)
        self.assertGreater(r.report["counts"]["fork_nodes"], 0)
        self.assertEqual(r.report["counts"]["split_nodes"], 0)

    def test_output_is_grouped_by_subobject_even_if_the_input_is_not(self):
        m = quad_mesh([SQUARE, SQUARE, SQUARE], subobject=[1, 0, 1], parents=(-1, 0))
        r = darkbsp.build(m, none())
        self.assertEqual(list(r.poly_source), [1, 0, 2])

    def test_every_polygon_is_in_exactly_one_list(self):
        r = darkbsp.build(load_model("subobjects"), none())
        self.assertEqual(sorted(r.node_list), list(range(42)))

    def test_untextured_flag_shrinks_the_record(self):
        r = darkbsp.build(quad_mesh([SQUARE], flags=[darkbsp.FLAG_UNTEXTURED]), none())
        self.assertEqual(r.report["budgets"]["pgon_bytes"], 13 + 4 * 4)

    def test_partial_mode_lists_opaque_polygons_first(self):
        m = quad_mesh([SQUARE, SQUARE, SQUARE], flags=[darkbsp.FLAG_TRANSLUCENT, 0, 0])
        r = darkbsp.build(m, none(mode="partial"))
        self.assertEqual(list(r.poly_source), [1, 2, 0])

    def test_partial_mode_is_refused_when_own_lists_are_untrusted(self):
        t = darkbsp.Traversal(own_lists="untrusted")
        r = darkbsp.build(quad_mesh([SQUARE]), none(mode="partial", traversal=t))
        self.assertEqual(codes(r.report["errors"]), {"MODE_UNSUPPORTED": []})
        self.assertFalse(r.report["built"])


class Validation(unittest.TestCase):
    def check(self, quads, code, **kw):
        r = darkbsp.build(quad_mesh(quads, **kw), none())
        self.assertEqual(codes(r.report["errors"]), {code: [0]})
        self.assertFalse(r.report["built"])
        self.assertFalse(r.report["ok"])
        for a in ARRAYS:
            self.assertEqual(len(getattr(r, a)), 0, a)

    def test_zero_area_face_is_degenerate(self):
        self.check([[(0, 0, 0), (1, 0, 0), (2, 0, 0)]], "DEGENERATE")

    def test_repeated_corner_is_degenerate(self):
        self.check([[(0, 0, 0), (1, 0, 0), (1, 0, 0), (0, 1, 0)]], "DEGENERATE")

    def test_folded_quad_is_not_planar(self):
        self.check([[(0, 0, 0), (1, 0, 0), (1, 1, 0.2), (0, 1, 0)]], "NOT_PLANAR")

    def test_arrow_quad_is_not_convex(self):
        self.check([[(0, 0, 0), (2, 0, 0), (0.5, 0.5, 0), (0, 2, 0)]], "NOT_CONVEX")

    def test_nan_is_non_finite(self):
        self.check([[(0, 0, 0), (1, 0, float("nan")), (1, 1, 0), (0, 1, 0)]], "NON_FINITE")

    def test_plane_against_the_winding_is_a_mismatch(self):
        self.check([SQUARE], "PLANE_MISMATCH", planes=[(0, 0, -1, 0)])

    def test_wrong_d_on_a_flat_face_is_a_mismatch(self):
        self.check([SQUARE], "PLANE_MISMATCH", planes=[(0, 0, 1, -0.5)])

    def test_all_bad_faces_are_listed_in_one_call(self):
        bad = [(0, 0, 0), (1, 0, 0), (1, 1, 0.2), (0, 1, 0)]
        r = darkbsp.build(quad_mesh([bad, SQUARE, bad]), none())
        self.assertEqual(codes(r.report["errors"]), {"NOT_PLANAR": [0, 2]})

    def test_small_warp_is_kept_and_reported(self):
        warped = [(0, 0, 0.002), (1, 0, -0.002), (1, 1, 0.002), (0, 1, -0.002)]
        r = darkbsp.build(quad_mesh([warped]), none())
        self.assertTrue(r.report["ok"])
        self.assertEqual(codes(r.report["warnings"]).get("OFF_PLANE"), [0])
        self.assertAlmostEqual(r.report["counts"]["max_off_plane"], 0.002, places=5)
        strict = darkbsp.build(quad_mesh([warped]), none(planar_tol=0.0))
        self.assertEqual(codes(strict.report["errors"]), {"NOT_PLANAR": [0]})

    def test_malformed_buffers_raise_value_error(self):
        m = quad_mesh([SQUARE])
        bad = [
            dict(vertices=array("f", [0.0] * 11)),             # not a multiple of 3
            dict(poly_flags=array("B", [0, 0])),               # P mismatch
            dict(loop_vertex=array("I", [0, 1, 2, 99])),       # index out of range
            dict(vertices=array("d", [0.0] * 12)),             # wrong item size
            dict(subobj_parent=array("i", [0])),               # parent not before child
            dict(poly_subobject=array("I", [3])),              # subobject out of range
        ]
        for change in bad:
            with self.subTest(change=list(change)):
                fields = {f: getattr(m, f) for f in m.__dataclass_fields__}
                fields.update(change)
                with self.assertRaises(ValueError):
                    darkbsp.build(darkbsp.Mesh(**fields), none())

    def test_joint_buffers_come_together_and_are_checked(self):
        m = load_model("subobjects", joints=True)
        S = len(m.subobj_parent)
        self.assertTrue(darkbsp.build(m, none()).report["ok"])
        nan = array("f", m.subobj_range)
        nan[3] = math.nan
        bad = [
            dict(subobj_basis=None),                                # one of the three missing
            dict(subobj_motion=None, subobj_range=None),
            dict(subobj_basis=array("f", [0.0] * (9 * S - 9))),     # wrong length
            dict(subobj_motion=array("B", [0] * (S + 1))),
            dict(subobj_range=array("f", [0.0] * S)),
            dict(subobj_motion=array("B", [3] * S)),                # no such motion
            dict(subobj_range=nan),
        ]
        for change in bad:
            with self.subTest(change=list(change)):
                fields = {f: getattr(m, f) for f in m.__dataclass_fields__}
                fields.update(change)
                with self.assertRaises(ValueError):
                    darkbsp.build(darkbsp.Mesh(**fields), none())

    def test_joint_buffers_do_not_change_the_unsorted_layout(self):
        plain, with_joints = load_model("subobjects"), load_model("subobjects", joints=True)
        a, b = darkbsp.build(plain, none()), darkbsp.build(with_joints, none())
        for f in ARRAYS:
            self.assertEqual(getattr(a, f).tobytes(), getattr(b, f).tobytes(), f)
        self.assertEqual(codes(a.report["warnings"]), codes(b.report["warnings"]))

    def test_a_basis_that_is_no_rotation_is_used_and_reported(self):
        m = load_model("features", joints=True)
        fields = {f: getattr(m, f) for f in m.__dataclass_fields__}
        basis = array("f", m.subobj_basis)
        basis[9] = 2.0  # the flap, stretched along x
        fields["subobj_basis"] = basis
        rep = darkbsp.build(darkbsp.Mesh(**fields), none()).report
        self.assertTrue(rep["ok"])
        entry = [w for w in rep["warnings"] if w["code"] == "SUBOBJECT_BASIS"]
        self.assertEqual([w["subobjects"] for w in entry], [[1]])
        self.assertNotIn("SUBOBJECT_BASIS", codes(darkbsp.build(m, none()).report["warnings"]))

    def test_unknown_option_values_raise_value_error(self):
        for kw in (dict(strategy="best"), dict(mode="half"), dict(planar_tol=0.5),
                   dict(traversal=darkbsp.Traversal(list_order="sideways"))):
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):
                    darkbsp.build(quad_mesh([SQUARE]), darkbsp.Options(**kw))

    def test_signed_and_raw_byte_buffers_are_accepted(self):
        m = quad_mesh([SQUARE])
        fields = {f: getattr(m, f) for f in m.__dataclass_fields__}
        fields["loop_vertex"] = array("i", m.loop_vertex)
        fields["vertices"] = struct.pack("<12f", *m.vertices)
        r = darkbsp.build(darkbsp.Mesh(**fields), none())
        self.assertTrue(r.report["ok"])

    def test_the_item_type_of_a_two_dimensional_buffer_is_checked(self):
        m = quad_mesh([SQUARE])
        fields = {f: getattr(m, f) for f in m.__dataclass_fields__}

        def shaped(code):
            a = array(code, m.vertices)
            return memoryview(a).cast("B").cast(code, shape=[len(a) // 3, 3])
        fields["vertices"] = shaped("f")
        r = darkbsp.build(darkbsp.Mesh(**fields), none())
        self.assertEqual(r.poly_loop_start.tolist(), darkbsp.build(m, none()).poly_loop_start.tolist())
        fields["vertices"] = shaped("d")  # float64, as numpy makes by default
        with self.assertRaises(ValueError):
            darkbsp.build(darkbsp.Mesh(**fields), none())


class Report(unittest.TestCase):
    def test_report_shape(self):
        r = darkbsp.build(load_model("mixed"), none())
        rep = r.report
        for key in ("ok", "built", "backend", "version", "mode", "strategy_used", "seed",
                    "traversal", "budgets", "counts", "per_subobject", "timing_ms", "self_check",
                    "warnings", "errors"):
            self.assertIn(key, rep)
        self.assertEqual(rep["backend"], darkbsp.BACKEND)
        self.assertEqual(rep["strategy_used"], "none")
        self.assertEqual(rep["traversal"]["name"], "H0")
        self.assertEqual(rep["counts"]["polys_in"], 17)

    def test_the_cut_rule_is_echoed_and_an_unsorted_build_does_not_claim_it(self):
        # the wrapper reads a missing or 0 echo as "this core ignored the rule"
        for m in (load_model("mixed"), load_model("big_over_total"), quad_mesh([[(0, 0, 0), (1, 0, 0), (2, 0, 0)]])):
            rep = darkbsp.build(m, none(params={"cut_rule": 1.0})).report
            self.assertEqual(rep["cut_rule"], 0.0)
            self.assertNotIn("ORDER_RELAXED", codes(rep["warnings"]))

    def test_the_report_says_if_the_input_is_over_the_limit_before_any_cut(self):
        for name, over in (("big_under", False), ("big_over_total", True)):
            self.assertIs(darkbsp.build(load_model(name), none()).report["budgets"]["over_before_cuts"], over, name)

    def test_time_budget_above_the_cap_is_clamped_with_a_warning(self):
        r = darkbsp.build(quad_mesh([SQUARE]), none(time_budget_ms=500000))
        self.assertIn("TIME_BUDGET_CLAMPED", codes(r.report["warnings"]))


@unittest.skipUnless(darkbsp.BACKEND == "native", "needs the native module")
class StubParity(unittest.TestCase):
    def test_native_none_equals_the_stub(self):
        for name in FIXTURE_BYTES:
            for mode in ("full", "partial"):
                with self.subTest(model=name, mode=mode):
                    m = load_model(name)
                    a = darkbsp.build(m, none(mode=mode, self_check=False))
                    b = _stub.build(m, none(mode=mode, self_check=False))
                    for f in ARRAYS:
                        self.assertEqual(getattr(a, f).tobytes(), getattr(b, f).tobytes(), f)
                    for key in ("ok", "built", "budgets", "counts", "per_subobject"):
                        self.assertEqual(a.report[key], b.report[key], key)
                    self.assertEqual(codes(a.report["errors"]), codes(b.report["errors"]))

    def test_native_and_stub_agree_on_bad_faces(self):
        bad = [(0, 0, 0), (1, 0, 0), (1, 1, 0.2), (0, 1, 0)]
        arrow = [(0, 0, 0), (2, 0, 0), (0.5, 0.5, 0), (0, 2, 0)]
        m = quad_mesh([bad, SQUARE, arrow, [(0, 0, 0), (1, 0, 0), (2, 0, 0)]])
        a, b = darkbsp.build(m, none()), _stub.build(m, none())
        self.assertEqual(codes(a.report["errors"]), codes(b.report["errors"]))


@unittest.skipUnless(darkbsp.BACKEND == "native", "needs the native module")
class NativeOrdering(unittest.TestCase):
    def test_greedy_cuts_the_crossing_planes_once_and_passes_the_self_check(self):
        r = darkbsp.build(load_model("crossing_planes"), darkbsp.Options(strategy="greedy"))
        rep = r.report
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertEqual(rep["strategy_used"], "greedy")
        self.assertEqual((rep["counts"]["cuts"], rep["counts"]["polys_out"], len(r.new_vert_t)), (1, 3, 2))
        self.assertEqual(rep["self_check"]["hard"], 0)
        self.assertEqual(rep["self_check"]["relative_to"], "H0")
        split = [i for i, t in enumerate(r.node_type) if t == 1]
        self.assertEqual(len(split), 1)
        self.assertGreaterEqual(r.node_plane_poly[split[0]], 0)
        self.assertEqual(sorted(r.node_list), [0, 1, 2])

    def test_auto_is_the_default_and_orders_every_model_that_fits(self):
        for name in ("cube_opaque", "nested_glass_boxes", "cyclic_quads", "foliage_cluster", "mixed", "subobjects"):
            with self.subTest(model=name):
                rep = darkbsp.build(load_model(name)).report
                self.assertTrue(rep["ok"], rep["errors"])
                self.assertEqual(rep["self_check"]["hard"], 0)

    def test_auto_searches_with_lookahead_when_greedy_is_over_a_budget(self):
        m = load_model("foliage_cluster")
        greedy = darkbsp.build(m, darkbsp.Options(strategy="greedy")).report["budgets"]["pgon_bytes"]
        rep = darkbsp.build(m, darkbsp.Options(pgon_limit=greedy - 1, time_budget_ms=120000)).report
        self.assertEqual((rep["strategy_used"], rep["restarts_done"]), ("lookahead", 0))
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertLess(rep["budgets"]["pgon_bytes"], greedy)

    def test_every_strategy_answers_under_its_own_name(self):
        m = load_model("foliage_cluster")
        for name in ("lookahead", "restarts", "baseline_qbsp", "baseline_old"):
            with self.subTest(strategy=name):
                rep = darkbsp.build(m, darkbsp.Options(strategy=name, seed=3, params={"restarts": 4})).report
                self.assertEqual(rep["strategy_used"], name)
                self.assertNotIn("STRATEGY_FALLBACK", [w["code"] for w in rep["warnings"]])
                # the old exporter's flat list is the one that cannot be right
                self.assertEqual(rep["self_check"]["hard"] == 0, name != "baseline_old")
                self.assertEqual(rep["ok"], name != "baseline_old")
        self.assertEqual(darkbsp.build(m, darkbsp.Options(strategy="restarts", params={"restarts": 4})).report["restarts_done"], 4)

    def test_free_planes_are_opt_in_and_pass_the_self_check(self):
        m = load_model("foliage_cluster")
        free = lambda r: [i for i, t in enumerate(r.node_type) if t == 1 and r.node_plane_poly[i] < 0 and any(r.node_plane[4 * i:4 * i + 4])]
        self.assertEqual(free(darkbsp.build(m, darkbsp.Options(strategy="greedy"))), [])
        r = darkbsp.build(m, darkbsp.Options(strategy="greedy", params={"free_planes": 1}))
        self.assertTrue(free(r))
        self.assertTrue(r.report["ok"], r.report["errors"])
        self.assertEqual(r.report["self_check"]["hard"], 0)

    def test_sweep_planes_are_opt_in_and_pass_the_self_check(self):
        m = load_model("foliage_cluster")
        free = lambda r: [i for i, t in enumerate(r.node_type) if t == 1 and r.node_plane_poly[i] < 0 and any(r.node_plane[4 * i:4 * i + 4])]
        plain = darkbsp.build(m, darkbsp.Options(strategy="greedy"))
        for level in (1, 2):
            r = darkbsp.build(m, darkbsp.Options(strategy="greedy", params={"sweep_planes": level}))
            self.assertTrue(free(r))
            self.assertTrue(r.report["ok"], r.report["errors"])
            self.assertEqual(r.report["self_check"]["hard"], 0)
            self.assertLess(r.report["counts"]["cuts"], plain.report["counts"]["cuts"])

    RELAXED = {"cut_rule": 1.0, "min_part": 0.0}

    def relaxed_entries(self, rep):
        return [w for w in rep["warnings"] if w["code"] == "ORDER_RELAXED"]

    def test_the_relaxed_cut_rule_fits_a_model_and_warns_with_the_pairs(self):
        m = load_model("foliage_cluster")
        strict = darkbsp.build(m, darkbsp.Options(strategy="greedy")).report
        self.assertEqual((strict["cut_rule"], self.relaxed_entries(strict)), (0.0, []))
        limit = 8000  # the correct tree needs more, whatever the search
        failed = darkbsp.build(m, darkbsp.Options(pgon_limit=limit)).report
        self.assertEqual((failed["ok"], list(codes(failed["errors"])), failed["cut_rule"]), (False, ["PGON_BUDGET"], 0.0))
        rep = darkbsp.build(m, darkbsp.Options(pgon_limit=limit, params=self.RELAXED)).report
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertEqual((rep["errors"], rep["cut_rule"]), ([], 1.0))
        entry, = self.relaxed_entries(rep)
        self.assertIs(type(entry["pairs"]), int)
        self.assertGreater(entry["pairs"], 0)
        self.assertGreater(len(entry["polys"]), 1)
        self.assertTrue(set(entry["polys"]) <= set(range(50)))
        self.assertGreater(rep["self_check"]["hard"], 0)

    def test_a_relaxed_build_that_is_still_too_big_fails_on_the_size_alone(self):
        rep = darkbsp.build(load_model("foliage_cluster"), darkbsp.Options(pgon_limit=2000, node_limit=100, params=self.RELAXED)).report
        self.assertEqual((rep["ok"], set(codes(rep["errors"])), rep["cut_rule"]), (False, {"PGON_BUDGET", "NODE_BUDGET"}, 1.0))
        self.assertEqual(len(self.relaxed_entries(rep)), 1)
        # not built at all
        rep = darkbsp.build(quad_mesh([[(0, 0, 0), (1, 0, 0), (2, 0, 0)]]), darkbsp.Options(params=self.RELAXED)).report
        self.assertEqual((rep["built"], rep["cut_rule"], self.relaxed_entries(rep)), (False, 1.0, []))

    def test_a_relaxed_build_without_a_wrong_pair_says_zero(self):
        # the wrapper prints "an unknown number" if the entry is missing
        rep = darkbsp.build(load_model("crossing_planes"), darkbsp.Options(params=self.RELAXED)).report
        self.assertEqual([(w["pairs"], w["polys"]) for w in self.relaxed_entries(rep)], [(0, [])])
        self.assertTrue(rep["ok"])
        unchecked = darkbsp.build(load_model("crossing_planes"), darkbsp.Options(params=self.RELAXED, self_check=False)).report
        self.assertEqual(self.relaxed_entries(unchecked), [])

    def test_a_child_subobject_is_called_between_its_parents_faces(self):
        for joints in (False, True):
            with self.subTest(joints=joints):
                r = darkbsp.build(load_model("features", joints=joints), darkbsp.Options(strategy="greedy"))
                rep = r.report
                self.assertTrue(rep["ok"], rep["errors"])
                self.assertEqual((rep["self_check"]["hard"], rep["self_check"]["cross_subobject"]), (0, 0))
                self.assertEqual(rep["warnings"], [])
                call = list(r.node_type).index(2)
                listed = r.node_list_start[call + 1] - r.node_list_start[call]
                # floor, card and ghost before the flap; the lamp, which hangs above it, after
                self.assertEqual((r.node_before[call], listed), (3, 4))
                self.assertEqual(r.poly_source[r.node_list[r.node_list_start[call] + 3]], 2)

    def test_the_old_sort_leaves_the_child_last_and_the_self_check_says_so(self):
        rep = darkbsp.build(load_model("features"), darkbsp.Options(strategy="baseline_old")).report
        self.assertGreater(rep["self_check"]["cross_subobject"], 0)
        self.assertIn("SUBOBJECT_ORDER", codes(rep["warnings"]))

    def test_children_with_joints_are_ordered_and_the_impossible_ones_are_named(self):
        plain = darkbsp.build(load_model("subobjects"), darkbsp.Options(strategy="greedy")).report
        rep = darkbsp.build(load_model("subobjects", joints=True), darkbsp.Options(strategy="greedy")).report
        subs = {w["code"]: w.get("subobjects") for w in rep["warnings"]}
        # arm and lever turn through the top of the base; the knob sticks through the door
        self.assertEqual((subs.get("SUBOBJECT_MOTION"), subs.get("SUBOBJECT_UNORDERED")), ([1, 6], [5]))
        self.assertIn("SUBOBJECT_ORDER", subs)
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertEqual(rep["self_check"]["hard"], 0)
        self.assertEqual((rep["counts"]["fork_nodes"], rep["counts"]["cuts"]), (0, 0))
        # without the joints nothing is known to move: no motion warning
        self.assertNotIn("SUBOBJECT_MOTION", codes(plain["warnings"]))
        self.assertEqual(plain["self_check"]["cross_subobject"], rep["self_check"]["cross_subobject"])

    def test_none_is_not_certified(self):
        rep = darkbsp.build(load_model("crossing_planes"), none()).report
        self.assertIsNone(rep["self_check"])
        self.assertTrue(rep["ok"])

    def test_self_check_can_be_switched_off(self):
        rep = darkbsp.build(load_model("crossing_planes"), darkbsp.Options(strategy="greedy", self_check=False)).report
        self.assertIsNone(rep["self_check"])
        self.assertTrue(rep["ok"])

    def test_buffers_from_other_array_types_give_the_same_bits(self):
        m = load_model("foliage_cluster")
        fields = {f: getattr(m, f) for f in m.__dataclass_fields__}
        fields["loop_vertex"] = array("i", m.loop_vertex)
        fields["poly_loop_start"] = bytes(m.poly_loop_start)
        a = darkbsp.build(m, darkbsp.Options(strategy="greedy"))
        b = darkbsp.build(darkbsp.Mesh(**fields), darkbsp.Options(strategy="greedy"))
        for f in ARRAYS:
            self.assertEqual(getattr(a, f).tobytes(), getattr(b, f).tobytes(), f)


@unittest.skipUnless(darkbsp.BACKEND == "native", "needs the native module")
class SameBytesAsBefore(unittest.TestCase):
    """`greedy` and `lookahead` with graze 0 write what they wrote before the other plane scores
    and the grazing limit came (commit 1257b50). A change of these hashes is a change of files."""

    HASHES = {
        ("cyclic_quads", "greedy"): "5f44bef89e331f72",
        ("cyclic_quads", "lookahead"): "5f44bef89e331f72",
        ("foliage_cluster", "greedy"): "c5ce86c66e610e51",
        ("foliage_cluster", "lookahead"): "abb8204b690d27fa",
        ("mixed", "greedy"): "6636d03f84ebca5b",
        ("mixed", "lookahead"): "6636d03f84ebca5b",
        ("warped_rock", "greedy"): "1fd0e4d4dc691992",
        ("warped_rock", "lookahead"): "d5ed8f3ddb0aa993",
    }

    def test_greedy_and_lookahead_give_the_same_bytes(self):
        with open(os.path.join(HERE, "fixtures", "warped_rock.json")) as f:
            rock = json.load(f)
        rock = quad_mesh([[rock["vertices"][i] for i in f] for f in rock["faces"]])
        for (name, strategy), want in self.HASHES.items():
            with self.subTest(model=name, strategy=strategy):
                m = rock if name == "warped_rock" else load_model(name)
                for params in ({}, {"graze": 0.0}):
                    r = darkbsp.build(m, darkbsp.Options(strategy=strategy, planar_tol=0.1, params=params))
                    h = hashlib.sha256(b"".join(getattr(r, f).tobytes() for f in ARRAYS))
                    self.assertEqual(h.hexdigest()[:16], want)


@unittest.skipUnless(darkbsp.BACKEND == "native", "needs the native module")
class Corners(unittest.TestCase):
    def test_a_face_with_over_64_corners_is_refused(self):
        # DromEd draws 64 corners and crashes on 128
        for n, want in ((64, {}), (65, {"TOO_MANY_CORNERS": [0]})):
            disc = [(math.cos(math.tau * k / n), math.sin(math.tau * k / n), 0) for k in range(n)]
            with self.subTest(corners=n):
                rep = darkbsp.build(quad_mesh([disc]), darkbsp.Options(strategy="greedy")).report
                self.assertEqual(codes(rep["errors"]), want)


class Grazing(unittest.TestCase):
    """params.graze (core.md 8.1): a floor 10 across, and a card, 6 wide, that reaches 0.005
    through it: a piece as large as a square with 1.7 % of the size."""

    MESH = quad_mesh([[(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)],
                      [(5, 2, -0.005), (5, 8, -0.005), (5, 8, 3), (5, 2, 3)]])

    def test_the_uncut_sliver_is_named_and_is_no_error(self):
        rep = darkbsp.build(self.MESH, darkbsp.Options(strategy="greedy", params={"graze": 0.02})).report
        self.assertTrue(rep["ok"], rep["errors"])
        self.assertEqual((rep["graze"], rep["counts"]["cuts"], rep["self_check"]["hard"]), (0.02, 0, 0))
        entry, = rep["warnings"]
        self.assertEqual((entry["code"], entry["pairs"], entry["polys"]), ("ORDER_GRAZED", 1, [0, 1]))
        self.assertTrue(entry["msg"].startswith("1 pair(s)"), entry["msg"])

    def test_without_the_limit_the_face_is_cut_and_nothing_is_said(self):
        rep = darkbsp.build(self.MESH, darkbsp.Options(strategy="greedy")).report
        self.assertEqual((rep["graze"], rep["counts"]["cuts"], rep["self_check"]["hard"]), (0.0, 1, 0))
        self.assertNotIn("ORDER_GRAZED", codes(rep["warnings"]))


    def test_a_pair_that_warp_and_grazing_both_excuse_is_still_named(self):
        # A is warped by 0.01, B flat 0.005 behind A's plane: given up to the warp, and within
        # the grazing limit of 0.02 too
        a = [(-1, -1, 0.01), (1, -1, -0.01), (1, 1, 0.01), (-1, 1, -0.01)]
        b = [(-1, -1, -0.005), (1, -1, -0.005), (1, 1, -0.005), (-1, 1, -0.005)]
        for graze in (0.0, 0.01):
            with self.subTest(graze=graze):
                rep = darkbsp.build(quad_mesh([a, b]), darkbsp.Options(strategy="greedy", params={"graze": graze})).report
                said = {w["code"]: w["msg"] for w in rep["warnings"]}
                self.assertEqual([c for c in said if c in ("ORDER_GRAZED", "EPSILON_BAND")], ["EPSILON_BAND"])
                self.assertTrue(said["EPSILON_BAND"].startswith("1 pair(s) of faces may be drawn"), said)

    def test_a_child_through_its_parents_face_is_judged_exactly(self):
        # a double-sided wall, and a box of a child that reaches 0.005 through it: the builder
        # never grazes a child, so neither does the checker
        wall = [(0, 0, 0), (0, 10, 0), (0, 10, 10), (0, 0, 10)]
        c = [(x, y, z) for x in (-0.005, 2) for y in (3, 5) for z in (3, 5)]
        box = [[c[i] for i in f] for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]
        m = quad_mesh([wall, wall[::-1]] + box, subobject=[0, 0] + [1] * 6, parents=(-1, 0))
        exact, grazing = (darkbsp.build(m, darkbsp.Options(strategy="greedy", params={"graze": g})).report for g in (0.0, 0.05))
        self.assertGreater(exact["self_check"]["cross_subobject"], 0)
        self.assertEqual(grazing["self_check"]["cross_subobject"], exact["self_check"]["cross_subobject"])
        self.assertNotIn("ORDER_GRAZED", codes(grazing["warnings"]))


def draw_order(r, eye):
    """The output polygons in the order H0 draws them for `eye` (one subobject, no forks or calls)."""
    out = []

    def walk(n):
        s, e, nb = r.node_list_start[n], r.node_list_start[n + 1], r.node_before[n]
        if r.node_type[n] == 0:
            out.extend(r.node_list[s:e])
            return
        a, b, c, d = r.node_plane[4 * n:4 * n + 4]
        assert r.node_type[n] == 1 and (a, b, c), n
        out.extend(r.node_list[s:s + nb])
        front = a * eye[0] + b * eye[1] + c * eye[2] + d > 0
        for child in (r.node_a[n], r.node_b[n])[::1 if front else -1]:
            walk(child)
        out.extend(r.node_list[s + nb:e])

    walk(r.subobj_node[0] + 1)
    return out


def drawn_wrong(r, faces, margin=1e-3):
    """Pairs of input faces, both exactly flat, that the result draws in the wrong order for
    some eye. No tolerance band: a point x of the face drawn first lies `margin` in front of
    the other face's plane, a point y of the other lies `margin` behind the first one's, and the
    eye looks along y -> x from beyond x. It sees both fronts and x hides y."""
    def plane(f):  # Newell
        n = [sum((p[(k + 1) % 3] - q[(k + 1) % 3]) * (p[(k + 2) % 3] + q[(k + 2) % 3]) for p, q in zip(f, f[1:] + f[:1])) for k in range(3)]
        size = math.hypot(*n)
        n = [x / size for x in n]
        return n + [-sum(n[k] * sum(p[k] for p in f) / len(f) for k in range(3))]

    def dist(pl, p):
        return pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3]

    def beyond(pts, pl, side):  # centre of the part of a convex polygon where side * dist > margin
        h = [side * dist(pl, p) - margin for p in pts]
        part = []
        for i in range(len(pts)):
            j = (i + 1) % len(pts)
            if h[i] > 0:
                part.append(pts[i])
            if h[i] * h[j] < 0:
                t = h[i] / (h[i] - h[j])
                part.append([pts[i][k] + t * (pts[j][k] - pts[i][k]) for k in range(3)])
        return [sum(p[k] for p in part) / len(part) for k in range(3)] if part else None

    planes = [plane(f) for f in faces]
    flat = [max(abs(dist(pl, p)) for p in f) < 1e-6 for f, pl in zip(faces, planes)]
    verts = [c for f in faces for c in f] + [r.new_vertices[i:i + 3] for i in range(0, len(r.new_vertices), 3)]
    polys = [(q, r.poly_source[q], [verts[v] for v in r.loop_vertex[r.poly_loop_start[q]:r.poly_loop_start[q + 1]]])
             for q in range(len(r.poly_source)) if flat[r.poly_source[q]]]
    wrong = set()
    for i, si, pi in polys:
        for j, sj, pj in polys:
            x = beyond(pi, planes[sj], 1) if si != sj else None
            y = beyond(pj, planes[si], -1) if x else None
            if y:
                order = draw_order(r, [x[k] + 10 * (x[k] - y[k]) for k in range(3)])
                if order.index(i) < order.index(j):
                    wrong.add((si, sj))
    return wrong


@unittest.skipUnless(darkbsp.BACKEND == "native", "needs the native module")
class WarpedFaces(unittest.TestCase):
    """params.warp_band 0: the warp of a face that `planar_tol` keeps excuses no other face
    (core.md 8.1). The default, 1, is the rule from before 2026-12-26."""
    OWN = {"warp_band": 0.0}

    def test_a_face_inside_the_warp_of_another_faces_plane_is_still_ordered(self):
        # A is warped by 0.01 (0.35 % of its diameter: kept at the default tolerance) and comes
        # first in the input. B is flat, 0.005 behind A's plane, right under A: B must be drawn
        # first. With warp_band 1 B counts as lying on A's plane and the input order stands.
        a = [(-1, -1, 0.01), (1, -1, -0.01), (1, 1, 0.01), (-1, 1, -0.01)]
        b = [(-1, -1, -0.005), (1, -1, -0.005), (1, 1, -0.005), (-1, 1, -0.005)]
        r = darkbsp.build(quad_mesh([a, b]), darkbsp.Options(strategy="greedy", params=self.OWN))
        self.assertTrue(r.report["ok"], r.report["errors"])
        self.assertEqual(codes(r.report["warnings"]).get("OFF_PLANE"), [0])
        self.assertEqual([r.poly_source[q] for q in draw_order(r, (0, 0, 5))], [1, 0])
        self.assertEqual((r.report["counts"]["cuts"], r.report["self_check"]["hard"]), (0, 0))

    def test_warp_band_1_is_the_default_and_the_rule_from_before(self):
        # params.warp_band 1: the warp of A widens A's plane for B. B, 0.005 behind A's plane,
        # lies on it then, and the input order stands. The report echoes the value and says
        # what the order is worth.
        a = [(-1, -1, 0.01), (1, -1, -0.01), (1, 1, 0.01), (-1, 1, -0.01)]
        b = [(-1, -1, -0.005), (1, -1, -0.005), (1, 1, -0.005), (-1, 1, -0.005)]
        for params in ({}, {"warp_band": 1.0}):
            r = darkbsp.build(quad_mesh([a, b]), darkbsp.Options(strategy="greedy", params=params))
            self.assertTrue(r.report["ok"], r.report["errors"])
            self.assertEqual([r.poly_source[q] for q in draw_order(r, (0, 0, 5))], [0, 1])
            self.assertEqual((r.report["warp_band"], r.report["self_check"]["hard"]), (1.0, 0))
            band, = [w for w in r.report["warnings"] if w["code"] == "EPSILON_BAND"]
            self.assertIn("right only up to their warp", band["msg"])
        self.assertEqual(darkbsp.build(quad_mesh([a, b]), darkbsp.Options(strategy="greedy", params=self.OWN)).report["warp_band"], 0.0)

    def test_two_warped_faces_of_one_shape_stacked_closer_than_their_warp_are_ordered(self):
        # A decal on a wall, both warped the same way, 0.005 apart; the upper one comes first in
        # the input. Each crosses the other's plane four times, so no cut is possible; with its
        # own warp as slack each is on one side of the other, and the lower one is drawn first.
        # With warp_band 1 each lies on the other's plane and the input order stands.
        lower = [(-1, -1, 0.01), (1, -1, -0.01), (1, 1, 0.01), (-1, 1, -0.01)]
        upper = [(x, y, z + 0.005) for x, y, z in lower]
        r = darkbsp.build(quad_mesh([upper, lower]), darkbsp.Options(strategy="greedy", params=self.OWN))
        self.assertTrue(r.report["ok"], r.report["errors"])
        self.assertEqual([r.poly_source[q] for q in draw_order(r, (0, 0, 5))], [1, 0])
        self.assertEqual((r.report["counts"]["cuts"], r.report["internal"]["uncuttable"], r.report["self_check"]["hard"]), (0, 0, 0))
        self.assertIn("EPSILON_BAND", codes(r.report["warnings"]))

    def test_flat_faces_are_never_drawn_wrong_because_of_warped_faces_around_them(self):
        with open(os.path.join(HERE, "fixtures", "warped_rock.json")) as f:
            m = json.load(f)
        faces = [[m["vertices"][i] for i in f] for f in m["faces"]]
        r = darkbsp.build(quad_mesh(faces), darkbsp.Options(strategy="greedy", planar_tol=0.1, params=self.OWN))
        self.assertTrue(r.report["ok"], r.report["errors"])
        # exact judge, flat faces only. With warp_band 1: (125, 128), (159, 161), (186, 188)
        self.assertEqual(drawn_wrong(r, faces), set())
        # What is left is said: a warped face is ordered as if it were flat on its plane, and the
        # report names the faces of the pairs that this can draw wrong.
        band, = [w for w in r.report["warnings"] if w["code"] == "EPSILON_BAND"]
        self.assertIn("as if it were flat on its plane", band["msg"])
        self.assertTrue(band["polys"])
        self.assertTrue(set(band["polys"]) & set(codes(r.report["warnings"])["OFF_PLANE"]))


# a floor and a wall beside it: each crosses the other's plane, they do not touch
APART = [[(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [(3, 0, -1), (5, 0, -1), (5, 0, 1), (3, 0, 1)]]


def with_planes(planes, subobject=None, **kw):
    return dataclasses.replace(quad_mesh(APART, **kw), split_planes=array("f", [x for p in planes for x in p]),
                               split_subobject=array("I", subobject if subobject is not None else [0] * len(planes)))


class SplitPlanes(unittest.TestCase):
    def test_the_count_of_distinct_planes_is_reported(self):
        planes = [(1, 0, 0, -2), (-1, 0, 0, 2), (0, 0, 1, -7)]
        for build in (darkbsp.build, _stub.build):
            r = build(with_planes(planes), none())
            self.assertEqual(r.report["split_planes"], {"given": 2, "used": 0, "cuts": 0, "idle": [0, 2]})
            self.assertNotIn("split_planes", build(quad_mesh(APART), none()).report)

    def test_both_buffers_or_neither_and_one_subobject_per_plane(self):
        good = with_planes([(1, 0, 0, -2)])
        bad = (dataclasses.replace(good, split_subobject=None), dataclasses.replace(good, split_planes=None),
               with_planes([(1, 0, 0, -2)], subobject=[]), with_planes([(1, 0, 0, -2)], subobject=[1]),
               with_planes([(0, 0, 0, 0)]), with_planes([(math.nan, 0, 0, 0)]))
        for build in (darkbsp.build, _stub.build):
            for i, mesh in enumerate(bad):
                with self.subTest(case=i, build=build.__module__), self.assertRaises(ValueError):
                    build(mesh, none())

    @unittest.skipIf(darkbsp.BACKEND != "native", "needs the native core")
    def test_a_split_plane_replaces_a_cut_also_in_the_background(self):
        options = darkbsp.Options(strategy="greedy")
        self.assertEqual(darkbsp.build(quad_mesh(APART), options).report["counts"]["cuts"], 1)
        mesh = with_planes([(1, 0, 0, -2)])
        for r in (darkbsp.build(mesh, options), darkbsp.start(mesh, options).result()):
            self.assertEqual((r.report["counts"]["cuts"], r.report["split_planes"]["used"]), (0, 1))
            self.assertIn(-1, [r.node_plane_poly[i] for i, t in enumerate(r.node_type) if t == 1])
            self.assertTrue(r.report["ok"], r.report["errors"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
