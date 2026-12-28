"""full_speed: the Windows slowdown is off during an export and afterwards as it was, unless somebody else
changed it. Reads the setting back from Windows; other systems only check that nothing fails.

    python tests/wrapper/test_full_speed.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "addon", "dark_bin"))
from full_speed import CHANGED, off, restore, setting  # noqa: E402

WINDOWS, SLOW, FAST = (0, 0), (1, 1), (1, 0)  # Windows decides; always slow; never slow


def run(before, during=None):
    """The setting while the export runs, and after it."""
    assert setting(before) == before
    off()
    off()  # harmless twice
    running = setting()
    if during:
        setting(during)
    restore()
    restore()
    assert not CHANGED
    return running, setting()


if setting() is None:
    off()
    restore()
    print("SKIP no power throttling here")
    sys.exit()
for before in (WINDOWS, SLOW, (4, 4), (5, 5)):
    running, after = run(before)
    assert running[0] & 1 and not running[1] & 1, (before, running)
    assert running[1] & 4 == before[1] & 4, "the timer setting stays"
    assert after == before, (before, after)
print("PASS off while it runs, then as before")
assert run(FAST) == (FAST, FAST)
print("PASS off already: not touched")
for other in (FAST, SLOW, WINDOWS):
    assert run(WINDOWS, other)[1] == other, other
print("PASS changed by somebody else meanwhile: kept, also if they switched it off too")
setting(WINDOWS)
