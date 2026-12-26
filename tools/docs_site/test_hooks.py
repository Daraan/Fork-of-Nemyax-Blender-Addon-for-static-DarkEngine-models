"""Run with the documentation environment: python tools/docs_site/test_hooks.py"""

from hooks import github_lists

assert github_lists("Text:\n- a\n  - b\n    c\n- d") == "Text:\n\n- a\n    - b\n        c\n- d"
assert github_lists("1. one\n\n   ![p](p.png)\n\n2. two") == "1. one\n\n    ![p](p.png)\n\n2. two"
assert github_lists("- a\n\n  ```sh\n  - x\n    y\n  ```") == "- a\n\n    ```sh\n    - x\n      y\n    ```"
assert github_lists("```\nText\n- a\n  - b\n```\n\nend") == "```\nText\n- a\n  - b\n```\n\nend"
assert github_lists("- a:\n  1. b") == "- a:\n\n    1. b"
assert github_lists("3. a\n\n   more\n4. b") == "3. a\n\n    more\n\n4. b"
assert github_lists("- a\n\n  1. b\n- c") == "- a\n\n    1. b\n\n- c"
print("ok")
