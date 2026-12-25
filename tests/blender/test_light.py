"""Light normals per corner and the material shader setting (run inside Blender 4.5 / 5.3):

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/test_light.py

As in Blender / Flat / Gouraud / Phong on a cube, the Blender mesh left alone, custom normals
through every sort (cut corners interpolated), and import -> export (Don't sort) giving back the
light normals and joint numbers of the file. Prints light-table and file sizes, default against
the old vertex normals. Uses addon/dark_bin from the repo and the fixtures.
"""

import math
import os
import sys
import tempfile

import bmesh
import bpy
import mathutils as mu

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(REPO, "addon"), os.path.join(REPO, "core", "python")]
import cases  # noqa: E402
import dark_bin  # noqa: E402
import darkbsp  # noqa: E402
from dark_bin import bin_to_ir, binreader, writer  # noqa: E402

dark_bin.register()
TMP = tempfile.mkdtemp()
OPTIONS = {**cases.OPTIONS, "vertex_normals": False, "sorting": "none"}
failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


def reset():
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images):
        for item in list(coll):
            coll.remove(item)


def export(name="out", **options):
    path = os.path.join(TMP, name + ".bin")
    assert bpy.ops.export_scene.dark_bin(filepath=path, **{**OPTIONS, **options}) == {'FINISHED'}
    with open(path, "rb") as f:
        return f.read()


def corners(data):
    """[(subobject, corner position, light normal)] of a .bin, positions relative to the bbox
    centre (an export may move the origin)."""
    ir = bin_to_ir.to_ir(binreader.read_bin(data))
    lo, hi = (mu.Vector(ir["bbox"][k]) for k in ("min", "max"))
    mid = (lo + hi) / 2
    return [(s["name"], mu.Vector(s["vertices"][v]) - mid, mu.Vector(n))
            for s in ir["subobjects"] for p in s["polygons"] for v, n in zip(p["v"], p["ln"])]


def worst(data, want):
    """Largest distance between a corner's light normal and want(position, normal)."""
    return max((n - want(co, n)).length for _, co, n in corners(data))


def material(name, shader="BLENDER"):
    mat = bpy.data.materials.new(name)
    mat.dark_shader = shader
    return mat


def cube(shader="BLENDER", smooth=False):
    reset()
    me = bpy.data.meshes.new("cube")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = smooth
    me.materials.append(material("stone", shader))
    obj = bpy.data.objects.new("cube", me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def face_normal(co, n):
    """The axis the light normal is closest to: the face normal of a cube face (corner
    positions alone cannot tell the three faces of a corner apart)."""
    k = max(range(3), key=lambda i: abs(n[i]))
    return mu.Vector([math.copysign(1.0, co[k]) if i == k else 0.0 for i in range(3)])


def corner_normal(co, n):
    return co.normalized()  # the smooth normal of a cube corner: all three faces, equal angles


def test_cube():
    cube()
    check(worst(export(), face_normal) < 0.01, "As in Blender, flat cube: face normal per corner")
    old = export(vertex_normals=True)
    check(worst(old, corner_normal) < 0.01, "vertex normals (old exporter): smooth even on a flat cube")
    obj = cube(smooth=True)
    check(worst(export(), corner_normal) < 0.01, "As in Blender, smooth cube: shared corner normal")
    obj.data.materials[0].dark_shader = "FLAT"
    check(worst(export(), face_normal) < 0.01, "Flat on a smooth cube: face normal per corner")
    check(all(p.use_smooth for p in obj.data.polygons) and not obj.data.has_custom_normals,
          "the Blender mesh is left smooth, no custom normals added")
    obj = cube("GOURAUD")
    gouraud = export()
    check(worst(gouraud, corner_normal) < 0.01, "Gouraud on a flat cube: smooth normals")
    check(all(not p.use_smooth for p in obj.data.polygons), "the Blender mesh stays flat")
    obj.data.materials[0].dark_shader = "PHONG"
    check(export() == gouraud, "Phong writes the same bytes as Gouraud")
    for e in obj.data.edges:  # the top face's edges sharp
        e.use_edge_sharp = all(obj.data.vertices[v].co.z > 0 for v in e.vertices)
    check(worst(export(), top_hard) < 0.01, "Gouraud, sharp edges around the top: they stay hard")
    for e in obj.data.edges:
        e.use_edge_sharp = False
    top = material("top", "FLAT")
    obj.data.materials.append(top)
    for p in obj.data.polygons:
        p.material_index = int(p.normal.z > 0.5)
    check(worst(export(), top_hard) < 0.01, "a Flat face beside Gouraud faces: not smoothed across")


def top_hard(co, n):
    if co.z < 0:
        return co.normalized()
    if n.z > 0.5:
        return mu.Vector((0.0, 0.0, 1.0))
    return mu.Vector((co.x, co.y, 0.0)).normalized()  # the two side faces only


def lean(co, n):
    """Custom normals of the crossing quads: leaning along the other quad's direction."""
    if abs(n.z) > abs(n.x):  # quad in z = 0
        return mu.Vector((0.3 * co.x, 0.0, math.copysign(1.0, n.z))).normalized()
    return mu.Vector((math.copysign(1.0, n.x), 0.0, 0.3 * co.z)).normalized()


def crossing():
    """Two quads crossing each other, so a BSP sort must cut them, with custom normals."""
    reset()
    me = bpy.data.meshes.new("cross")
    me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0),
                    (0, -1, -1), (0, 1, -1), (0, 1, 1), (0, -1, 1)], [], [(0, 1, 2, 3), (4, 5, 6, 7)])
    me.materials.append(material("glass"))
    for p in me.polygons:
        p.use_smooth = True
    me.normals_split_custom_set([lean(me.vertices[l.vertex_index].co, me.polygons[l.index // 4].normal)
                                 for l in me.loops])
    obj = bpy.data.objects.new("cross", me)
    bpy.context.scene.collection.objects.link(obj)


def test_sorts():
    crossing()
    for sorting, extra in (("none", {}), ("vgs", {}), ("bsp", {}),
                           ("tree", {"bsp_mode": "full", "bsp_strategy": "greedy"})):
        if sorting == "tree" and darkbsp.BACKEND != "native":
            print("SKIP tree sort: no native darkbsp")
            continue
        data = export(**{"sorting": sorting, **extra})
        pieces = len(binreader.read_bin(data)["polygons"])
        cut = sorting in ("bsp", "tree")
        check(worst(data, lean) < 0.02 and (pieces > 2) == cut,
              f"{sorting}: custom normals kept, cut corners interpolated ({pieces} polygons)")


def packed(data):
    """{(subobject, polygon corners, corner): packed light} of a .bin, plus the joint numbers."""
    m = binreader.read_bin(data)
    out = {}
    for s, polys in zip(m["subobjects"], bin_to_ir.subobject_polygons(m)[0]):
        name = bin_to_ir.text(s["name"])
        for i in polys:
            p = m["polygons"][i]
            key = (tuple(sorted(tuple(round(c, 4) for c in m["vertices"][v]) for v in p["verts"])),
                   tuple(round(c, 2) for c in m["normals"][p["norm"]]))  # double-sided: two faces
            for v, k in zip(p["verts"], p["lights"]):
                out[name, key, tuple(round(c, 4) for c in m["vertices"][v])] = m["lights"][k][2]
    return out, {bin_to_ir.text(s["name"]): s["parm"] for s in m["subobjects"] if s["type"]}  # moving parts


def test_round_trip():
    for name in ("cube_opaque", "mixed", "foliage_cluster", "subobjects_joints", "features"):
        with open(os.path.join(cases.FIXTURES_DIR, name + ".none.bin"), "rb") as f:
            data = binreader.read_bin(f.read())
        for i, r in enumerate(data["lights"]):  # normals no shading rule would give
            z = 1 - 2 * (i * 7 % 101) / 101
            x = math.sqrt(1 - z * z)
            r[2] = int.from_bytes(writer.pack_light((x * math.cos(i * 2.4), x * math.sin(i * 2.4), z)), "little")
        for s in data["subobjects"]:
            if s["type"]:  # the importer keeps the joint number of moving parts
                s["parm"] = 10 + s["parm"] % 7
        path = os.path.join(TMP, name + ".lights.bin")
        with open(path, "wb") as f:
            f.write(binreader.write_bin(data))
        reset()
        assert bpy.ops.import_scene.dark_bin(filepath=path) == {'FINISHED'}
        with open(path, "rb") as f:
            want, joints = packed(f.read())
        got, got_joints = packed(export(name, use_origin="World"))
        off = [k for k in want if got.get(k) != want[k]]
        err = max((mu.Vector(bin_to_ir.unpack_light(got[k])) - mu.Vector(bin_to_ir.unpack_light(want[k]))).length
                  for k in off if k in got) if off else 0.0
        # Blender keeps custom normals a little coarser: a value can round to the next 1/256
        check(err < 2 / 256 and joints == got_joints and got.keys() == want.keys(),
              f"{name}: import, export: light normals {len(off)} of {len(want)} corners off (worst {err:.4f}),"
              f" joints {got_joints == joints}")


def test_growth():
    print("[light] model: lights / bytes, vertex normals -> As in Blender (default)")
    for name, setup, overrides in cases.cases():
        setup()
        sizes = []
        for vn in (True, False):
            try:
                data = export("growth", **{**overrides, "vertex_normals": vn})
            except RuntimeError as e:
                print(f"[light]   {name}: refused, {e}")
                break
            sizes.append((len(binreader.read_bin(data)["lights"]), len(data)))
        if len(sizes) < 2:
            continue
        print(f"[light]   {name}: {sizes[0][0]} / {sizes[0][1]} -> {sizes[1][0]} / {sizes[1][1]}")


print("[light] blender", bpy.app.version_string, "darkbsp", darkbsp.BACKEND)
for test in (test_cube, test_sorts, test_round_trip, test_growth):
    test()
print(f"test_light: {len(failures)} failed")
for f in failures:
    print("  ", f)
assert not failures
