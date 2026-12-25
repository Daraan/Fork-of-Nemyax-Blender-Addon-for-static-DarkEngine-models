"""binreader dict -> intermediate model (docs/model_ir.md). Stdlib only, no bpy.

to_ir(read_bin(data)) is the inverse of writer.build_bin as far as the file keeps the data. The
polygons come from the nodes the engine would walk, so a polygon in no node is left out (and
counted). unsplit.undo_cuts can replace them before the conversion.
"""

try:
    from .binreader import NODE_CALL, NODE_SPLIT, NODE_SUBOBJ, BinFormatError
except ImportError:  # plain-Python tests import the module directly
    from binreader import NODE_CALL, NODE_SPLIT, NODE_SUBOBJ, BinFormatError

MOTION_NAMES = {0: "none", 1: "rotate", 2: "slide"}
PGON_TMAP = 0x03
PGON_LIT = 0x18
PGON_COLOUR_MODE, PGON_PALETTE = 0x60, 0x20
USE_TRANS, USE_ILLUM = 1, 2  # header mat_flags


def text(raw):
    return raw.split(b"\0")[0].decode("latin-1")


def unpack_light(packed):
    """Inverse of writer.pack_light: three signed 10-bit fields, 8 of them fraction bits."""
    out = []
    for shift in (22, 12, 2):
        c = packed >> shift & 0x3FF
        out.append((c - 1024 if c & 0x200 else c) / 256)
    return out


def subtree(nodes, start, sub):
    """[(node, child offsets)] of one subobject, parents before children. Other subobjects'
    nodes end the walk. nodes: {offset: node}."""
    out, stack, seen = [], [start], set()
    while stack:
        off = stack.pop()
        if off not in nodes or off in seen:
            raise BinFormatError(f"bad node link to {off} in subobject {sub}")
        seen.add(off)
        n = nodes[off]
        if n["type"] == NODE_SUBOBJ:
            kids = [off + 3] if n["subobj"] == sub else []
        elif n["type"] == NODE_SPLIT:
            kids = [n["behind"], n["front"]]
        elif n["type"] == NODE_CALL:
            kids = [n["call"]]
        else:
            kids = []
        out.append((n, kids))
        stack.extend(kids)
    return out


def subobject_polygons(m):
    """(polygon indices per subobject in file order, number of polygons in no node). Checks every
    index a polygon holds, so the callers can use them freely."""
    limits = [("verts", len(m["vertices"])), ("lights", len(m["lights"])), ("uvs", len(m["uvs"]))]
    for p in m["polygons"]:
        if p["num"] < 3 or p["norm"] >= len(m["normals"]) or any(
                max(p.get(k, (0,)), default=0) >= n for k, n in limits if k in p):
            raise BinFormatError(f"polygon at {p['offset']} has a bad corner or normal index")
    nodes = {n["offset"]: n for n in m["nodes"]}
    at = {p["offset"]: i for i, p in enumerate(m["polygons"])}
    out, used = [], set()
    for si, s in enumerate(m["subobjects"]):
        refs = {o for n, _ in subtree(nodes, s["node_start"], si) for o in n.get("polys", ())}
        if not refs <= at.keys():
            raise BinFormatError(f"subobject {si} lists a polygon that does not exist")
        out.append(sorted(at[o] for o in refs))
        used.update(out[-1])
    return out, len(m["polygons"]) - len(used)


def _order(subs):
    """[(file index, parent file index or None)] depth-first over the child / next links. A
    subobject without a link to it hangs under the first one."""
    linked = {s[k] for s in subs for k in ("child", "next") if s[k] >= 0}
    root = next((i for i in range(len(subs)) if i not in linked), 0)
    out, seen = [], set()

    def visit(first, parent):
        stack = [(first, parent)]
        while stack:
            i, par = stack.pop()
            if i in seen or not 0 <= i < len(subs):
                continue
            seen.add(i)
            out.append((i, par))
            stack.append((subs[i]["next"], par))
            stack.append((subs[i]["child"], i))
    visit(root, None)
    for i in range(len(subs)):
        if i not in seen and i not in linked:
            visit(i, root)
    for i in range(len(subs)):  # links in a circle
        visit(i, root)
    return out


def _matrix(xform):
    if not any(xform):
        return [[float(r == c) for c in range(4)] for r in range(4)]
    return [[xform[r], xform[3 + r], xform[6 + r], xform[9 + r]] for r in range(3)] + [
        [0.0, 0.0, 0.0, 1.0]]


class _Materials:
    """IR materials, made on first use. One file material becomes two if it has lit and unlit
    polygons, because `bright` belongs to the material in Blender."""

    def __init__(self, m):
        h = m["header"]
        self.flags = h.get("mat_flags", 0)
        self.slots = {r[2]: (r, a) for r, a in
                      zip(m["materials"], m["aux"] or [()] * len(m["materials"]))}
        self.index, self.out = {}, []

    def get(self, p):
        slot, lit = p["data"], bool(p["type"] & PGON_LIT)
        # not textured, palette mode: data is a colour of the palette, which the file does not have
        palette = p["type"] & 7 != PGON_TMAP and p["type"] & PGON_COLOUR_MODE == PGON_PALETTE
        key = (slot, lit, palette)
        if key not in self.index:
            self.index[key] = len(self.out)
            record, aux = (None, ()) if palette else self.slots.get(slot, (None, ()))
            alpha = aux[0] if len(aux) > 1 and self.flags & USE_TRANS else 1.0
            ir = {"name": text(record[0]) if record else f"color{slot}",
                  # 0 means "not translucent"; Blender's 0 would hide the face
                  "alpha": alpha or 1.0,
                  "emission": aux[1] if len(aux) > 1 and self.flags & USE_ILLUM else 0.0}
            ir["transparent"] = 0.0 < ir["alpha"] < 1.0
            if not lit:
                ir["bright"] = True
            if record is None:
                ir["color"] = [0.5, 0.5, 0.5]
            elif record[1] == 1:  # colour material: 0x00BBGGRR
                ir["color"] = [(record[3] >> s & 255) / 255 for s in (0, 8, 16)]
            self.out.append(ir)
        return self.index[key]


def _subobject(m, s, polygons, materials):
    index = {v: k for k, v in enumerate(sorted({v for p in polygons for v in p["verts"]}))}
    ir_polys = []
    total = [[0.0] * 3 for _ in index]
    for p in polygons:
        ln = [unpack_light(m["lights"][i][2]) for i in p["lights"]]
        for v, n in zip(p["verts"], ln):
            total[index[v]] = [a + b for a, b in zip(total[index[v]], n)]
        q = {"v": [index[v] for v in p["verts"]][::-1],  # engine winding -> counter-clockwise
             "mat": materials.get(p),
             "uv": [list(m["uvs"][i]) for i in p.get("uvs", ())][::-1] or [[0.0, 0.0]] * p["num"],
             "normal": list(m["normals"][p["norm"]]),
             "ln": ln[::-1],
             "d": p["d"]}
        if p["type"] & 7 != PGON_TMAP:
            q["untextured"] = True
        ir_polys.append(q)
    return {"name": text(s["name"]),
            "matrix": _matrix(s["xform"]),
            "motion": {"type": MOTION_NAMES.get(s["type"], "none"), "min": s["min"], "max": s["max"]},
            "joint": s["parm"],
            "vhots": [{"id": i, "pos": list(pos)} for i, *pos in
                      m["vhots"][s["vhot_start"]:s["vhot_start"] + s["vhot_num"]]],
            "vertices": [list(m["vertices"][v]) for v in index],
            "normals": [_unit(n) for n in total],
            "polygons": ir_polys}


def _unit(n):
    size = sum(c * c for c in n) ** 0.5
    return [c / size for c in n] if size else [0.0, 0.0, 1.0]


def to_ir(m, polygons=None):
    """polygons: per subobject a list of polygon dicts to use instead of the file's (undo_cuts)."""
    if polygons is None:
        polygons = [[m["polygons"][i] for i in idx] for idx in subobject_polygons(m)[0]]
    if not m["subobjects"]:
        raise BinFormatError("the file has no subobject")
    h, materials = m["header"], _Materials(m)
    order = _order(m["subobjects"])
    new = {old: i for i, (old, _) in enumerate(order)}
    subs = []
    for old, parent in order:
        sub = _subobject(m, m["subobjects"][old], polygons[old], materials)
        sub["parent"] = None if parent is None else new[parent]
        subs.append(sub)
    flags = h.get("mat_flags", 0)
    return {"schema": "dark-bin-ir/1", "use_trans": bool(flags & USE_TRANS),
            "use_illum": bool(flags & USE_ILLUM),
            "bbox": {"min": list(h["bbox_min"]), "max": list(h["bbox_max"])},
            "materials": materials.out, "subobjects": subs}


# --- double-sided faces ----------------------------------------------------------------------

def _twins(polygons):
    groups = {}
    for i, p in enumerate(polygons):
        groups.setdefault(frozenset(p["v"]), []).append(i)
    return [groups[frozenset(p["v"])] for p in polygons]


def layers(polygons):
    """Layer number per IR polygon. Faces on the same corners (front and back of a double-sided
    face) get different layers, because a Blender mesh cannot hold both on the same vertices.
    Neighbours stay on one layer, so each side is one connected sheet."""
    twins = _twins(polygons)
    layer = [0 if len(g) == 1 else None for g in twins]
    if None not in layer:
        return layer
    edges = {}
    for i, p in enumerate(polygons):
        for a, b in zip(p["v"], p["v"][1:] + p["v"][:1]):
            edges.setdefault((a, b), []).append(i)

    def free(i, want=0):
        used = {layer[j] for j in twins[i]}
        return want if want not in used else min(k for k in range(len(used) + 1) if k not in used)

    stack = [i for i, x in enumerate(layer) if x == 0]
    for seed in range(len(polygons)):
        if layer[seed] is None and not stack:
            layer[seed] = free(seed)
            stack.append(seed)
        while stack:
            i = stack.pop()
            v = polygons[i]["v"]
            near = [j for a, b in zip(v, v[1:] + v[:1]) for j in edges.get((b, a), ())
                    if j not in twins[i]]
            for j in near + twins[i]:
                if layer[j] is None:
                    layer[j] = free(j, layer[i])
                    stack.append(j)
        if layer[seed] is None:
            layer[seed] = free(seed)
            stack.append(seed)
    return layer


def _reversed_pair(p, q):
    """The same corners the other way round, with the same UV: DBL copies the front's UV."""
    a, b = p["v"], q["v"]
    k = b.index(a[0])
    if a != b[k::-1] + b[:k:-1]:
        return False
    uv = dict(zip(b, q.get("uv", ())))
    return all(abs(s - t) < 1e-4 for v, w in zip(a, p.get("uv", ())) for s, t in zip(w, uv.get(v, w)))


def pairs_to_double_sided(ir):
    """Keep one face of each front / back pair and mark its material `double_sided`. Only for
    materials all of whose faces are such pairs. Returns the number of faces removed."""
    todo, single = [], set()
    for s in ir["subobjects"]:
        polys = s["polygons"]
        layer = layers(polys)
        for i, (p, g) in enumerate(zip(polys, _twins(polys))):
            if (len(g) != 2 or polys[g[0]]["mat"] != polys[g[1]]["mat"]
                    or not _reversed_pair(polys[g[0]], polys[g[1]])):
                single.add(p["mat"])
            elif layer[i] != min(layer[j] for j in g):  # a pair can lie on layers 1 and 2
                todo.append((s, i, p["mat"]))
    todo = [t for t in todo if t[2] not in single]
    for s, i, mat in reversed(todo):
        del s["polygons"][i]
        ir["materials"][mat]["double_sided"] = True
    return len(todo)
