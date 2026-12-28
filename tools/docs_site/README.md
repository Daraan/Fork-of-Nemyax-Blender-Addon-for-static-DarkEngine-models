# Documentation site

MkDocs with Material, published to GitHub Pages by hand (see "Publish by hand"); `.github/workflows/docs.yml` runs only when started by hand.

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

## Publish by hand

Works without GitHub Actions while Pages serves the `gh-pages` branch. It builds and pushes only the site:

```sh
REPO_URL=https://github.com/<owner>/<repo> SITE_URL=https://<owner>.github.io/<repo>/ mkdocs gh-deploy
```

Before that, look at new pictures and videos for personal paths.
