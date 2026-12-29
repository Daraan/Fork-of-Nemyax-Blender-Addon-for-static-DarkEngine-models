"""darkbsp.start, the build behind "Keep Blender responsive": the same bytes as darkbsp.build, and a
cancel that ends the native thread soon.

    python tests/wrapper/test_background.py    # needs the native darkbsp (core/build_wheel.sh)
"""

import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "addon", "dark_bin"), os.path.join(REPO, "core", "python")]
sys.path.append(os.path.join(REPO, "tools", "nonplanar"))
import bsp_adapter  # noqa: E402
import darkbsp  # noqa: E402
import merge_report  # noqa: E402
import solids  # noqa: E402

assert darkbsp.BACKEND == "native", "build the core first"
sphere, rng = solids.uv_sphere(24, 16), random.Random(3)
for v in sphere["vertices"]:
    k = 1 + rng.uniform(-0.02, 0.02)
    v[:] = [k * c for c in v]
ir = merge_report.solid(sphere)
kw = {"work_limit": 1_000_000, "planar_tol": 0.1}


def in_background(steps):
    shares = []
    try:
        job = darkbsp.start(*next(steps))
        while True:
            while not job.done():
                shares.append(job.share())
                time.sleep(0.002)
            job = darkbsp.start(*steps.send(job.result()))
    except StopIteration as e:
        return e.value, shares


res, _ = bsp_adapter.build(ir, **kw)
(res2, _), shares = in_background(bsp_adapter.build_steps(ir, progress=True, **kw))
assert res == res2, "start and build give different trees"
assert shares == sorted(shares) and max(shares) > 0, f"progress goes up: {shares[:5]} ... {shares[-5:]}"
print(f"PASS same tree, {len(shares)} looks, last share {shares[-1]:.0%}")

# The sphere's search ends within 0.3 s on today's core; the torus searches about 3 s. A bigger
# torus is over the size limit, and its build ends sooner.
torus = merge_report.solid(solids.torus(48, 24))
job = darkbsp.start(*next(bsp_adapter.build_steps(torus, planar_tol=0.1, work_limit=10**12)))
time.sleep(0.3)
assert not job.done(), "too fast for the cancel test"
t = time.perf_counter()
job.cancel()
try:
    job.result()
    raise SystemExit("FAIL a cancelled job returned a result")
except RuntimeError as e:
    assert "cancelled" in str(e), e
seconds = time.perf_counter() - t
assert seconds < 1, seconds
print(f"PASS cancelled after {seconds * 1000:.0f} ms")
assert bsp_adapter.build(ir, **kw)[0] == res, "a build after a cancelled one differs"
print("PASS the next build is not affected")
