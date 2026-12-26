# Documentation site

MkDocs with Material, published to GitHub Pages by `.github/workflows/docs.yml` (push to `main`, or run by hand).

Preview, from the repository root, in a virtual environment:

```sh
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-docs.txt   # Linux, macOS: .venv/bin/python
.venv/Scripts/python -m mkdocs serve
```

`docs/STATUS.md`, `docs/PLAN.md` and `docs/plans/` are not on the site. A new page needs a line in `nav` in
`mkdocs.yml`, else the build fails. `hooks.py` rewrites links to example folders (zip download) and to files that are
not on the site (to the repository), so pages keep their GitHub links.

Material for MkDocs gets fixes only until May 2027. The pinned versions keep working after that; its authors name
Zensical as the successor.
