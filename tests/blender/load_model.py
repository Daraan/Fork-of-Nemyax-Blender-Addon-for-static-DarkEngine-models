"""Build a Blender scene from a JSON test model (tests/models/README.md).

Use from another script run inside Blender:
    import load_model; load_model.build_scene("tests/models/cube_opaque.json")
or directly:
    blender -b --python tests/blender/load_model.py -- tests/models/cube_opaque.json [out.blend]

Transparency is set the way the exporter reads it: Principled BSDF "Alpha" default value
(the exporter writes it to the aux material `trans` field and sets mat_flags bit 0).
Optional material keys: "props" become custom properties (DBL, bright, TRANSP, ILLUM);
"principled": false removes the Principled BSDF (the material output stays unlinked).
"""

import json
import sys

import bpy
import mathutils


def clear_scene():
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials):
        for item in list(coll):
            coll.remove(item)


def make_material(spec):
    mat = bpy.data.materials.new(spec["name"])
    if mat.node_tree is None:  # Blender < 5.0 creates materials without a node tree
        mat.use_nodes = True
    principled = mat.node_tree.nodes["Principled BSDF"]
    if spec.get("principled", True):
        principled.inputs["Alpha"].default_value = spec["alpha"]
    else:
        mat.node_tree.nodes.remove(principled)
    for key, value in spec.get("props", {}).items():
        mat[key] = value
    if spec.get("split"):  # needs the registered add-on (Material.dark_split)
        mat.dark_split = spec["split"].upper()
    if spec["transparent"] and hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"  # viewport only; the exporter ignores it
    return mat


def build_scene(path_or_model):
    if isinstance(path_or_model, dict):
        model = path_or_model
    else:
        with open(path_or_model, encoding="utf-8") as f:
            model = json.load(f)
    clear_scene()
    mats = [make_material(m) for m in model["materials"]]
    scene_coll = bpy.context.scene.collection
    objs = []
    for s in model["subobjects"]:
        mesh = bpy.data.meshes.new(s["name"])
        mesh.from_pydata([tuple(v) for v in s["vertices"]], [], [p["v"] for p in s["polygons"]])
        for m in mats:
            mesh.materials.append(m)
        uv = mesh.uv_layers.new(name="UVMap")
        for poly, p in zip(mesh.polygons, s["polygons"]):
            poly.material_index = p["mat"]
            for li, (u, v) in zip(poly.loop_indices, p["uv"]):
                uv.data[li].uv = (u, v)
        mesh.validate()
        obj = bpy.data.objects.new(s["name"], mesh)
        scene_coll.objects.link(obj)
        if s["parent"] is not None:
            obj.parent = objs[s["parent"]]  # parent inverse stays identity
        obj.matrix_basis = mathutils.Matrix(s["matrix"])
        motion = s["motion"]
        if motion["type"] != "none":
            c = obj.constraints.new("LIMIT_ROTATION" if motion["type"] == "rotate"
                                    else "LIMIT_LOCATION")
            c.owner_space = "LOCAL"
            c.min_x, c.max_x = motion["min"], motion["max"]
        for vh in s["vhots"]:
            e = bpy.data.objects.new(f"vhot{vh['id']:02d}", None)
            scene_coll.objects.link(e)
            e.parent = obj
            e.location = vh["pos"]
        objs.append(obj)
    bpy.context.view_layer.update()
    return objs


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    build_scene(argv[0])
    if len(argv) > 1:
        bpy.ops.wm.save_as_mainfile(filepath=argv[1])
