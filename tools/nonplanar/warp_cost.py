"""Research tool: what the two rules for warped faces cost and show (docs/design/core.md 8.1).

    python tools/nonplanar/warp_cost.py ROOT DARKBSP_PARENT_DIR OUTDIR [filter]     # needs NumPy
    SET=2 ...                                                                       # tolerance curve

Per warped model (three merged rocks, DTrees) and variant: build (rocks strict, DTrees with the
add-on's ladder), write the .bin into OUTDIR, simulate it (painter in tree order against a depth
buffer of the same file, fan from the first stored corner; not an engine) and append a row to
OUTDIR/rows.tsv. Variants: params.warp_band 1 (rule before 2026-12-26) and 0, strategies, the
most warped faces triangulated, forced relaxed steps; SET=2: planar_tol with the faces that
NOT_PLANAR names triangulated, as the export's repair does."""
import sys, os, json, gzip, time, collections, math
import numpy as np
from concurrent.futures import ProcessPoolExecutor

ROOT, PKG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
for d in (PKG, os.path.join(ROOT, "addon", "dark_bin"), os.path.join(ROOT, "tools", "nonplanar"), os.path.join(ROOT, "tools", "order_check")):
    sys.path.insert(0, d)


def sim(path, eyes, size):
    """(total px, wrong px winding cull, wrong px plane cull): painter in tree order against a depth buffer of the same file."""
    import simulate, bin_look
    polys = simulate.from_bin(path); m = bin_look.load(path)
    for q in m["polygons"]: q["plane"] = [0, 0, 0, 1.0]
    pts = np.concatenate([p for p, _, _ in polys]); centre = (pts.min(0) + pts.max(0)) / 2
    radius = np.linalg.norm(pts - centre, axis=1).max()

    def render(order, eye, cull, depth_test):
        fwd, right, up = simulate.camera(eye, centre)
        axis = 0.36 * ((np.arange(size) + 0.5) / size * 2 - 1)
        depth = np.full((size, size), np.inf); ident = np.full((size, size), -1)
        for pid in order:
            p, normal, d = polys[pid]
            if cull == "plane" and normal @ eye + d <= 0: continue
            for i in range(1, len(p) - 1):
                tri = p[[0, i, i + 1]]; rel = tri - eye; z = rel @ fwd
                if z.min() <= 1e-9: continue
                u, v = rel @ right / z, rel @ up / z
                area = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0])
                if abs(area) < 1e-14 or (cull == "wind" and area > 0): continue
                x0, x1 = np.searchsorted(axis, [u.min(), u.max()]); y0, y1 = np.searchsorted(axis, [-v.max(), -v.min()])
                if x0 == x1 or y0 == y1: continue
                gx, gy = np.meshgrid(axis[x0:x1], -axis[y0:y1])
                w0 = ((u[1] - gx) * (v[2] - gy) - (u[2] - gx) * (v[1] - gy)) / area
                w1 = ((u[2] - gx) * (v[0] - gy) - (u[0] - gx) * (v[2] - gy)) / area
                w2 = 1 - w0 - w1
                inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
                zz = 1.0 / (w0 / z[0] + w1 / z[1] + w2 / z[2])
                if depth_test: inside &= zz < depth[y0:y1, x0:x1]
                depth[y0:y1, x0:x1][inside] = zz[inside]; ident[y0:y1, x0:x1][inside] = pid
        return depth, ident

    out = []
    for cull in ("wind", "plane"):
        tot = bad = 0
        for eye in simulate.eyes(eyes, 3.2 * radius):
            eye = eye + centre
            order = bin_look.draw_order(m, list(eye))
            zp, ip = render(order, eye, cull, False); zr, ir = render(order, eye, cull, True)
            seen = np.isfinite(zr); tot += int(seen.sum())
            with np.errstate(invalid="ignore"):
                bad += int((seen & (ip != ir) & (np.abs(zp - zr) > 0.002 * radius)).sum())
        out += [tot, bad]
    return out[0], out[1], out[3]


def newell(pts):
    n = [sum((p[(k + 1) % 3] - q[(k + 1) % 3]) * (p[(k + 2) % 3] + q[(k + 2) % 3]) for p, q in zip(pts, pts[1:] + pts[:1])) for k in range(3)]
    s = math.sqrt(sum(x * x for x in n)) or 1.0
    return [x / s for x in n]


def warp(ir):
    """Per polygon of subobject 0: off-plane distance against its stored normal (plane through the centroid)."""
    sub = ir["subobjects"][0]; out = []
    for p in sub["polygons"]:
        pts = [sub["vertices"][i] for i in p["v"]]; n = p["normal"]
        c = [sum(q[k] for q in pts) / len(pts) for k in range(3)]
        out.append(max(abs(sum(n[k] * (q[k] - c[k]) for k in range(3))) for q in pts))
    return out


def fan_out(ir, pick):
    sub = ir["subobjects"][0]; polys = []
    for i, p in enumerate(sub["polygons"]):
        if i not in pick:
            polys.append(p); continue
        k = len(p["v"]); a = k - 1
        for j in range(k - 2):
            idx = [j, j + 1, a]
            q = {f: [p[f][x] for x in idx] for f in ("v", "uv", "ln") if f in p}
            q["mat"] = p["mat"]; q["normal"] = newell([sub["vertices"][x] for x in q["v"]])
            polys.append(q)
    return dict(ir, subobjects=[dict(sub, polygons=polys)])


def triangulated(ir, share):
    """The `share` most warped faces (of those over 1e-5 x size) as fans from the corner the writer stores first (the last in the IR)."""
    sub = ir["subobjects"][0]; dev = warp(ir)
    size = max(max(v[k] for v in sub["vertices"]) - min(v[k] for v in sub["vertices"]) for k in range(3))
    warped = sorted((i for i, d in enumerate(dev) if d > 1e-5 * size), key=lambda i: -dev[i])
    pick = set(warped[:round(share * len(warped))])
    polys = []
    for i, p in enumerate(sub["polygons"]):
        if i not in pick:
            polys.append(p); continue
        k = len(p["v"]); a = k - 1
        for j in range(k - 2):
            idx = [j, j + 1, a]
            q = {f: [p[f][x] for x in idx] for f in ("v", "uv", "ln") if f in p}
            q["mat"] = p["mat"]; q["normal"] = newell([sub["vertices"][x] for x in q["v"]])
            polys.append(q)
    return dict(ir, subobjects=[dict(sub, polygons=polys)]), len(pick)


def models():
    import bsp_effect as be, merge, solids
    m = merge.Mesh(solids.rock()); m.coplanar(); m.fans(12.0); yield "rock_fan12", be.to_ir(m), 0.1
    m = merge.Mesh(solids.rock()); m.coplanar(); m.loose(0.01, 25.0); yield "rock_loose01", be.to_ir(m), 0.01
    m = merge.Mesh(solids.rock()); m.coplanar(); m.loose(0.03, 25.0); yield "rock_loose03", be.to_ir(m), 0.1
    yield "dtrees", json.load(gzip.open(os.path.join(ROOT, "tests/fixtures/ir/dtrees_3b_lod.none.json.gz"), "rt")), 0.01


def variants():
    V = []
    if os.environ.get("SET") == "2":
        for k in (1.0, 0.0):
            for t in (0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002, 0.0):
                V.append((f"k{k:g} greedy tol{t:g}+repair", "greedy", {"warp_band": k}, {"tol": t}, None))
        return V
    for k in (1.0, 0.0):
        for s in ("greedy", "lookahead", "auto"):
            V.append((f"k{k:g} {s}", s, {"warp_band": k}, 0.0, None))
    for k in (0.75, 0.5, 0.25, 0.1):
        V.append((f"k{k:g} greedy", "greedy", {"warp_band": k}, 0.0, None))
    for k in (1.0, 0.0):
        for share in (0.25, 0.5, 1.0):
            V.append((f"k{k:g} greedy tri{round(share * 100)}", "greedy", {"warp_band": k}, share, None))
    for k in (1.0, 0.0):
        for step in (0, 1):
            V.append((f"k{k:g} auto relaxed{step + 1}", "auto", {"warp_band": k}, 0.0, step))
    return V


def build_one(name, ir, tol, variant):
    import bsp_adapter, bsp_encode, writer
    vname, strategy, params, share, force = variant
    tris = 0
    if isinstance(share, dict):  # as the export does: triangulate what NOT_PLANAR names at this tolerance
        tol = share["tol"]
        _, rep = bsp_adapter.build(ir, "full", "greedy", planar_tol=tol)
        bad = set(bsp_adapter.repairable_polys(rep))
        ir, tris = fan_out(ir, bad), len(bad)
    elif share:
        ir, tris = triangulated(ir, share)
    steps = [None] + list(bsp_adapter.RELAXED_STEPS)
    if force is not None:
        steps = [bsp_adapter.RELAXED_STEPS[force]]
    data = None
    for k, step in enumerate(steps):
        t = time.perf_counter()
        res, rep = bsp_adapter.build(ir, "full", strategy, planar_tol=tol, relaxed=dict(params, **(step or {})))
        ms = (time.perf_counter() - t) * 1000
        err = None
        if rep.get("ok"):
            try: data = bsp_encode.encode(ir, res)
            except (writer.BinLimitError, bsp_encode.EncodeError) as e: err = e
        if data or not (bsp_adapter.size_failed(rep) or isinstance(err, writer.BudgetError)):
            break
    w = {x["code"]: x for x in rep.get("warnings", [])}
    band = w.get("EPSILON_BAND"); c = rep.get("counts") or {}; b = rep.get("budgets") or {}
    row = {"model": name, "variant": vname, "step": (force + 1 if force is not None else k) if data else "none", "tris": tris,
           "in": c.get("polys_in"), "faces": c.get("polys_out"), "cuts": c.get("cuts"), "pgon": b.get("pgon_bytes"), "node": b.get("node_bytes"),
           "fits": bool(data), "errors": ",".join(e["code"] for e in rep.get("errors", [])) or "-",
           "flat_pairs": int(band["msg"].split()[0]) if band and "may be drawn" in band["msg"] else 0,
           "relaxed_pairs": w.get("ORDER_RELAXED", {}).get("pairs", 0), "ms": round(ms)}
    path = None
    if data:
        path = os.path.join(OUT, f"{name}__{vname.replace(' ', '_')}.bin")
        open(path, "wb").write(data)
    return row, path


if __name__ == "__main__":
    only = sys.argv[4] if len(sys.argv) > 4 else ""
    rows, jobs = [], []
    with ProcessPoolExecutor(6) as pool:
        for name, ir, tol in models():
            for v in variants():
                if only and only not in v[0] and only not in name: continue
                row, path = build_one(name, ir, tol, v)
                eyes, size = (60, 160) if name == "dtrees" else (200, 200)
                jobs.append((row, pool.submit(sim, path, eyes, size) if path else None))
                print("built", row, flush=True)
        cols = ["model", "variant", "step", "tris", "in", "faces", "cuts", "pgon", "node", "fits", "errors", "flat_pairs", "relaxed_pairs", "ms", "px", "wrong_wind", "wrong_plane"]
        with open(os.path.join(OUT, "rows.tsv"), "a") as f:
            f.write("\t".join(cols) + "\n")
            for row, job in jobs:
                row["px"], row["wrong_wind"], row["wrong_plane"] = job.result() if job else ("", "", "")
                f.write("\t".join(str(row[c]) for c in cols) + "\n"); f.flush()
                print("done", *[row[c] for c in cols], flush=True)
