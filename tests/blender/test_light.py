"""Light normals per corner: the export option Shading and the material override (run inside
Blender 4.5 / 5.3):

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/test_light.py

Smooth / Flat / From Blender and the material values on a cube, the Blender mesh left alone,
rotated, scaled and mirrored objects (root and child), modifiers, repaired faces, custom normals
through every sort (cut corners interpolated), and import -> export (Don't sort) giving back the
light normals and joint numbers of the file. Prints light-table and file sizes per sort, default
against the old vertex normals. Uses addon/dark_bin from the repo and the fixtures.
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
NATIVE = darkbsp.BACKEND == "native"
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


def faces(data):
    """(largest distance light normal - polygon normal, smallest dot(polygon centre - subobject
    centre, polygon normal)): 0 and > 0 for a flat-lit convex body with its faces turned outwards."""
    ir = bin_to_ir.to_ir(binreader.read_bin(data))
    off, out = 0.0, 1.0
    for s in ir["subobjects"]:
        vs = [mu.Vector(v) for v in s["vertices"]]
        mid = sum(vs, mu.Vector()) / len(vs)
        for p in s["polygons"]:
            n = mu.Vector(p["normal"])
            off = max([off] + [(mu.Vector(ln) - n).length for ln in p["ln"]])
            out = min(out, (sum((vs[v] for v in p["v"]), mu.Vector()) / len(p["v"]) - mid).dot(n))
    return off, out


def unit(data):
    """Largest |length - 1| of a written light normal (packing: 1/256 per component)."""
    return max(abs(mu.Vector(bin_to_ir.unpack_light(r[2])).length - 1)
               for r in binreader.read_bin(data)["lights"])


def material(name, shader="FOLLOW"):
    mat = bpy.data.materials.new(name)
    mat.dark_shader = shader
    return mat


def cube(shader="FOLLOW", smooth=False, name="cube", clear=True):
    if clear:
        reset()
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = smooth
    me.materials.append(material("stone", shader) if clear else bpy.data.materials["stone"])
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def face_normal(co, n):
    """The axis the light normal is closest to: the face normal of a cube face (corner
    positions alone cannot tell the three faces of a corner apart)."""
    k = max(range(3), key=lambda i: abs(n[i]))
    return mu.Vector([math.copysign(1.0, co[k]) if i == k else 0.0 for i in range(3)])


def corner_normal(co, n):
    return co.normalized()  # the smooth normal of a cube corner: all three faces, equal angles


def top_hard(co, n):
    if co.z < 0:
        return co.normalized()
    if n.z > 0.5:
        return mu.Vector((0.0, 0.0, 1.0))
    return mu.Vector((co.x, co.y, 0.0)).normalized()  # the two side faces only


def test_cube():
    obj = cube()
    check(worst(export(), corner_normal) < 0.01, "Smooth (default), flat cube: smooth normals")
    check(all(not p.use_smooth for p in obj.data.polygons), "the Blender mesh stays flat")
    check(worst(export(shading="FLAT"), face_normal) < 0.01, "Flat: face normal per corner")
    check(worst(export(shading="BLENDER"), face_normal) < 0.01, "From Blender, flat cube: face normals")
    check(worst(export(vertex_normals=True), corner_normal) < 0.01, "vertex normals (old exporter)")
    obj = cube(smooth=True)
    check(worst(export(shading="BLENDER"), corner_normal) < 0.01, "From Blender, smooth cube: smooth")
    check(worst(export(shading="FLAT"), face_normal) < 0.01, "Flat on a smooth cube: face normals")
    check(all(p.use_smooth for p in obj.data.polygons) and not obj.data.has_custom_normals,
          "the Blender mesh is left smooth, no custom normals added")
    mat = obj.data.materials[0]
    for shader, want in (("FLAT", face_normal), ("BLENDER", corner_normal)):
        mat.dark_shader = shader
        check(worst(export(), want) < 0.01, f"material {shader} overrides Smooth")
    obj = cube("GOURAUD")
    gouraud = export(shading="FLAT")
    check(worst(gouraud, corner_normal) < 0.01, "material Gouraud overrides Flat: smooth")
    obj.data.materials[0].dark_shader = "PHONG"
    check(export(shading="FLAT") == gouraud, "Phong writes the same bytes as Gouraud")
    obj = cube()
    for e in obj.data.edges:  # the top face's edges sharp
        e.use_edge_sharp = all(obj.data.vertices[v].co.z > 0 for v in e.vertices)
    check(worst(export(), top_hard) < 0.01, "Smooth, sharp edges around the top: they stay hard")
    for e in obj.data.edges:
        e.use_edge_sharp = False
    obj.data.materials.append(material("top", "FLAT"))
    for p in obj.data.polygons:
        p.material_index = int(p.normal.z > 0.5)
    check(worst(export(), top_hard) < 0.01, "a Flat face beside smooth faces: not smoothed across")


def test_transforms():
    """Light normals follow rotation, non-uniform and mirrored scale; faces stay turned outwards."""
    for scale in ((2.0, 1.0, 0.5), (-2.0, 1.0, 0.5), (-1.0, -1.0, -1.0)):
        obj = cube()
        obj.rotation_euler, obj.scale = (0.3, 0.2, 0.5), scale
        for shading in ("FLAT", "BLENDER"):
            off, out = faces(export(shading=shading))
            check(off < 0.01 and out > 0, f"root, scale {scale}, {shading}: face normals, outwards"
                                          f" ({off:.4f}, {out:.3f})")
        obj.data.polygons.foreach_set("use_smooth", [True] * 6)
        ok = all(n.dot(co) > 0 for _, co, n in corners(export()))
        check(ok, f"root, scale {scale}, Smooth: light normals point outwards")
        obj.data.polygons.foreach_set("use_smooth", [False] * 6)
        root = cube(name="base", clear=False)
        root.location = (5.0, 0.0, 0.0)
        obj.parent = root
        off, out = faces(export(shading="BLENDER", use_origin="World"))
        check(off < 0.01 and out > 0, f"child, scale {scale}: face normals in its own space ({off:.4f}, {out:.3f})")


def test_modifiers():
    obj = cube(smooth=True)
    obj.modifiers.new("tri", 'TRIANGULATE')
    data = export(shading="BLENDER")
    check(len(binreader.read_bin(data)["polygons"]) == 12 and worst(data, corner_normal) < 0.01,
          "Triangulate modifier, From Blender: the evaluated mesh's smooth normals")
    check(faces(export(shading="FLAT"))[0] < 0.01, "and Flat: each triangle's own normal")
    obj = cube(smooth=True)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    if bpy.ops.object.shade_auto_smooth() != {'FINISHED'}:  # 4.5 headless: the asset is not loaded
        path = os.path.join(bpy.utils.system_resource('DATAFILES'), "assets", "geometry_nodes", "smooth_by_angle.blend")
        with bpy.data.libraries.load(path) as (src, dst):
            dst.node_groups = ["Smooth by Angle"]
        obj.modifiers.new("Smooth by Angle", 'NODES').node_group = dst.node_groups[0]
        print("[light] Smooth by Angle: node group appended from", path)
    for shading in ("BLENDER", "SMOOTH"):
        check(worst(export(shading=shading), face_normal) < 0.01,
              f"Smooth by Angle (30 degrees) on a cube, {shading}: the edges it makes sharp stay hard")


def test_repair():
    if not NATIVE:
        print("SKIP repair: no native darkbsp")
        return
    crossing(warp=0.2)
    data = export(sorting="tree", shading="FLAT", bsp_repair=True)
    n = len(binreader.read_bin(data)["polygons"])
    check(faces(data)[0] < 0.01 and n > 2, f"repaired (triangulated) faces, Flat: each piece's own normal ({n})")
    data = export(sorting="tree", shading="BLENDER", bsp_repair=True)
    n = len(binreader.read_bin(data)["polygons"])
    check(worst(data, lean) < 0.02 and n > 2, f"repaired faces, From Blender: custom normals kept ({n})")


def lean(co, n):
    """Custom normals of the crossing quads: leaning along the other quad's direction."""
    if abs(n.z) > abs(n.x):  # quad in z = 0
        return mu.Vector((0.3 * co.x, 0.0, math.copysign(1.0, n.z))).normalized()
    return mu.Vector((math.copysign(1.0, n.x), 0.0, 0.3 * co.z)).normalized()


def crossing(warp=0.0):
    """Two quads crossing each other, so a BSP sort must cut them, with custom normals."""
    reset()
    me = bpy.data.meshes.new("cross")
    me.from_pydata([(-1, -1, 0), (1, -1, warp), (1, 1, 0), (-1, 1, 0),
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
        if sorting == "tree" and not NATIVE:
            print("SKIP tree sort: no native darkbsp")
            continue
        data = export(**{"sorting": sorting, "shading": "BLENDER", **extra})
        pieces = len(binreader.read_bin(data)["polygons"])
        cut = sorting in ("bsp", "tree")
        check(worst(data, lean) < 0.02 and (pieces > 2) == cut,
              f"{sorting}, From Blender: custom normals kept, cut corners interpolated ({pieces} polygons)")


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
        got, got_joints = packed(export(name, use_origin="World"))  # default options
        off = [k for k in want if got.get(k) != want[k]]
        err = max((mu.Vector(bin_to_ir.unpack_light(got[k])) - mu.Vector(bin_to_ir.unpack_light(want[k]))).length
                  for k in off if k in got) if off else 0.0
        # not always exact, one 1/256 step at most: a packed value is not quite unit length (made
        # unit, it can round to the next step), and Blender stores a custom normal within a fraction
        # of a degree of its own smooth normal as that smooth normal
        check(err < 2 / 256 and joints == got_joints and got.keys() == want.keys(),
              f"{name}: import, export: light normals {len(off)} of {len(want)} corners off (worst {err:.4f}),"
              f" joints {got_joints == joints}")
    for m in bpy.data.materials:  # a matching material that follows the export option ...
        m.dark_shader = "FOLLOW"
    before = set(bpy.data.objects)
    bpy.ops.import_scene.dark_bin(filepath=path)
    new = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
    check(all(s.material.dark_shader == "BLENDER" for o in new for s in o.material_slots),
          "... is not reused: a new import keeps From Blender")
    reset()
    bpy.ops.import_scene.dark_bin(filepath=path, custom_normals=False)
    check(all(m.dark_shader == "FOLLOW" for m in bpy.data.materials),
          "imported without custom normals: materials follow the export option")


def test_growth():
    """Every case and sort: same outcome as the old vertex normals, unit light normals, sizes."""
    print("[light] model, sort: lights / bytes, vertex normals -> Smooth (default)")
    sorts = [("none", {}), ("vgs", {}), ("bsp", {})] + ([("tree", {})] if NATIVE else [])
    for name, setup, overrides in cases.cases():
        setup()
        for sorting, extra in sorts:
            sizes = []
            for vn in (True, False):
                try:
                    data = export("growth", **{**overrides, **extra, "sorting": sorting, "vertex_normals": vn})
                except RuntimeError as e:
                    sizes.append(str(e).split("\n")[0][-60:])
                    continue
                sizes.append((len(binreader.read_bin(data)["lights"]), len(data), unit(data), data))
            if isinstance(sizes[0], str) or isinstance(sizes[1], str):
                check(isinstance(sizes[0], str) == isinstance(sizes[1], str), f"{name} {sorting}: same outcome {sizes}")
                continue
            check(sizes[1][2] < 0.01, f"{name} {sorting}: light normals unit length ({sizes[1][2]:.4f})")
            flat = ""
            if sorting == "none":
                data = export("growth", **{**overrides, "sorting": sorting, "shading": "FLAT"})
                flat = f", Flat {len(binreader.read_bin(data)['lights'])} / {len(data)}"
            same = "same bytes"
            if sizes[0][3] != sizes[1][3]:
                a, b = packed(sizes[0][3])[0], packed(sizes[1][3])[0]
                d = [(mu.Vector(bin_to_ir.unpack_light(a[k])) - mu.Vector(bin_to_ir.unpack_light(b[k]))).length
                     for k in a if k in b and a[k] != b[k]]
                same = f"{len(d)} of {len(a)} corners differ, worst {max(d, default=0):.4f}"
            print(f"[light]   {name}, {sorting}: {sizes[0][0]} / {sizes[0][1]} -> {sizes[1][0]} / {sizes[1][1]}"
                  f" ({same}){flat}")


def test_faceless_parent():
    """A part without faces that carries others (the importer makes one for a pivot without
    polygons): refused with a message, not a traceback."""
    obj = cube()
    pivot = bpy.data.objects.new("pivot", bpy.data.meshes.new("pivot"))
    bpy.context.scene.collection.objects.link(pivot)
    obj.parent = pivot
    path = os.path.join(TMP, "pivot.bin")
    try:
        bpy.ops.export_scene.dark_bin(filepath=path, **OPTIONS)
        msg = ""
    except RuntimeError as e:
        msg = str(e)
    check("pivot has no faces but carries other parts" in msg and not os.path.exists(path),
          f"faceless parent: export refused with a message ({msg.strip()[-80:]})")


print("[light] blender", bpy.app.version_string, "darkbsp", darkbsp.BACKEND)
for test in (test_faceless_parent, test_cube, test_transforms, test_modifiers, test_repair, test_sorts,
             test_round_trip, test_growth):
    test()
print(f"test_light: {len(failures)} failed")
for f in failures:
    print("  ", f)
assert not failures
