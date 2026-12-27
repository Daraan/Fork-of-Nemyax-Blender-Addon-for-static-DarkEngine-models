"""Run with the documentation environment: python tools/docs_site/test_hooks.py"""

from pathlib import Path

from hooks import github_lists, point_at_parts, split_guide

assert github_lists("Text:\n- a\n  - b\n    c\n- d") == "Text:\n\n- a\n    - b\n        c\n- d"
assert github_lists("1. one\n\n   ![p](p.png)\n\n2. two") == "1. one\n\n    ![p](p.png)\n\n2. two"
assert github_lists("- a\n\n  ```sh\n  - x\n    y\n  ```") == "- a\n\n    ```sh\n    - x\n      y\n    ```"
assert github_lists("```\nText\n- a\n  - b\n```\n\nend") == "```\nText\n- a\n  - b\n```\n\nend"
assert github_lists("- a:\n  1. b") == "- a:\n\n    1. b"
assert github_lists("3. a\n\n   more\n4. b") == "3. a\n\n    more\n\n4. b"
assert github_lists("- a\n\n  1. b\n- c") == "- a\n\n    1. b\n\n- c"
guide = Path(__file__).parents[2] / "docs" / "guide" / "README.md"
text = guide.read_text(encoding="utf-8")
pages = split_guide(text)
lines = lambda t: sorted(line for line in t.split("\n") if line.strip() and not line.startswith("# "))
assert lines("".join(pages.values())) == lines(text)  # nothing lost, nothing twice
assert point_at_parts("[a](#export)", "guide/README.md") == "[a](export-import.md#export)"
assert point_at_parts("[a](#export)", "guide/export-import.md") == "[a](#export)"
assert point_at_parts("[a](../guide/README.md#vhots)", "dev/addon.md") == "[a](../guide/extras.md#vhots)"
assert point_at_parts("[a](#install)", "guide/extras.md") == "[a](README.md#install)"
assert point_at_parts("[a](#export)", "guide/materials.md") == "[a](#export)"
print("ok")
