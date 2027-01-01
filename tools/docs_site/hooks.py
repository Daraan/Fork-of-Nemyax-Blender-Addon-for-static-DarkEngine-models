"""MkDocs hook: make links that only work on GitHub work on the site, without editing pages.

- a link to a folder under guide/examples/ downloads that example as a zip
- a link to a file that is not on the site (outside docs/, or excluded) goes to the repository
- the user guide is one file on GitHub and several pages on the site (PARTS)
- lists written the GitHub way (sublists indented 2 or 3 spaces, no blank line before a list) are
  re-indented, because the Markdown parser of MkDocs wants 4 spaces and a blank line
"""

import io
import posixpath
import re
import subprocess
import zipfile
from pathlib import Path

from mkdocs.structure.files import File
from pymdownx.slugs import slugify

ITEM = re.compile(r"( *)([-*+]|\d+[.)])( +)")
FENCE = re.compile(r" *(```|~~~)")


def github_lists(markdown):
    out, levels = [], []  # levels: (column where the item text starts, is ordered) per open list
    fence, shift, previous = None, 0, ""
    loose = False  # an item of the open list has a second paragraph
    for line in markdown.split("\n"):
        indent = len(line) - len(line.lstrip(" "))
        if fence:
            if line.lstrip().startswith(fence):
                fence = None
            out.append(" " * max(indent + shift, 0) + line.lstrip(" "))
            previous = line
            continue
        item = ITEM.match(line)
        if item:
            siblings = len(levels)
            ordered, popped = item[2][0].isdigit(), []
            while levels and indent < levels[-1][0]:
                popped.append(levels.pop()[1])
            opens = len(levels) == siblings  # nothing closed: a new list or sublist
            starts = item[2] in ("-", "*", "+", "1.", "1)")
            above = ITEM.match(previous)
            # sane_lists: a sublist of the other kind needs a blank line too
            other_kind = above and above[2][0].isdigit() != ordered
            back = any(kind != ordered for kind in popped)  # out of a sublist of the other kind
            if previous.strip() and (opens and starts and (not above or other_kind)
                                     or back or loose and not opens and not above):
                out.append("")
            shift = 4 * len(levels) - indent
            levels.append((len(item[0]), ordered))
        elif line.strip():
            if not indent and not previous.strip():
                levels, loose = [], False
            elif levels and not previous.strip():
                loose = True
            depth = sum(column <= indent for column, _ in levels)
            shift = 4 * depth - levels[depth - 1][0] if depth else 0
        opening = FENCE.match(line)
        if opening:
            fence = opening[1]
        out.append(" " * max(indent + shift, 0) + line.lstrip(" ") if line.strip() else line)
        previous = line
    return "\n".join(out)


LINK = re.compile(r"(\]\()([^)\s#]+)(#[^)\s]*)?(\))")


GUIDE = "guide/README.md"
# "##" headings of the guide that get a page of their own; all others stay on GUIDE
PARTS = {
    "guide/export-import.md": ("Export and import", ["Import", "Export", "Import and export again",
                                                     "Many models at once"]),
    "guide/materials-textures.md": ("Materials", ["Materials", "Textures beside the .bin", "Texture names"]),
    "guide/extras.md": ("Moving parts, examples, help", ["Moving parts", "Vhots", "Split planes by hand", "Examples", "If something is wrong", "Not checked yet"]),
}
ANCHOR = re.compile(r"(\]\()([^)\s#]*)(#[^)\s]+)(\))")
slug = slugify(case="lower")
moved = {}  # heading anchor -> page of the guide that has it


def split_guide(markdown):
    pages = {page: [f"# {title}"] for page, (title, _) in PARTS.items()}
    pages[GUIDE] = []
    home = {heading: page for page, (_, headings) in PARTS.items() for heading in headings}
    page, found = GUIDE, set()
    moved.clear()
    # shortcut: splits at every line starting with "## ", also inside a code block; the guide has none there
    for part in re.split(r"(?m)^(?=## )", markdown):
        if part.startswith("## "):
            heading = part[3:part.index("\n")].strip()
            found.add(heading)
            page = home.get(heading, GUIDE)
        pages[page].append(part.rstrip())
        for title in re.findall(r"(?m)^##+ (.+?) *$", part):
            moved["#" + slug(title, "-")] = page
    if set(home) - found:
        raise ValueError(f"PARTS names headings that the guide does not have: {sorted(set(home) - found)}")
    return {page: "\n\n".join(parts) + "\n" for page, parts in pages.items()}


def point_at_parts(markdown, source):
    """Links to a heading of the guide follow it to its page."""
    base = posixpath.dirname(source)

    def rewrite(m):
        target = posixpath.normpath(posixpath.join(base, m[2])) if m[2] else source
        if target != GUIDE and target not in PARTS:
            return m[0]
        page = moved.get(m[3])
        if not page or ":" in m[2]:
            return m[0]  # unknown anchor: --strict reports it
        link = "" if page == source else posixpath.relpath(page, base or ".")
        return f"{m[1]}{link}{m[3]}{m[4]}"

    return ANCHOR.sub(rewrite, markdown)


def on_config(config):
    if not config.repo_url:  # local preview; the workflow sets REPO_URL
        url = subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True,
                             text=True, check=True).stdout.strip()
        url = re.sub(r"^(?:ssh://)?git@([^:/]+)[:/]", r"https://\1/", url)  # an SSH remote is no web link
        config.repo_url = url.removesuffix(".git")
    return config


def on_files(files, config):
    examples = Path(config.docs_dir, "guide", "examples")
    for folder in sorted(p for p in examples.iterdir() if p.is_dir()):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(examples).as_posix())
        files.append(File.generated(config, f"guide/examples/{folder.name}.zip",
                                    content=buffer.getvalue()))
    guide = files.get_file_from_path(GUIDE)
    files.remove(guide)
    for page, text in split_guide(Path(config.docs_dir, GUIDE).read_text(encoding="utf-8")).items():
        files.append(File.generated(config, page, content=text))
    return files


def on_page_markdown(markdown, page, config, files):
    base = posixpath.dirname(page.file.src_uri)

    def rewrite(m):
        target = m[2]
        if ":" in target:  # http:, mailto:
            return m[0]
        path = posixpath.normpath(posixpath.join("docs", base, target))
        on_disk = Path(config.config_file_path).parent / path
        if not on_disk.exists():
            return m[0]  # leave it, so --strict reports it
        if on_disk.is_dir() and path.startswith("docs/guide/examples/"):
            return f"{m[1]}{target.rstrip('/')}.zip{m[4]}"
        file = files.get_file_from_path(path.removeprefix("docs/"))
        if path.startswith("docs/") and file and not file.inclusion.is_excluded():
            return m[0]
        kind = "tree" if on_disk.is_dir() else "blob"
        return f"{m[1]}{config.repo_url}/{kind}/main/{path}{m[3] or ''}{m[4]}"

    return point_at_parts(LINK.sub(rewrite, github_lists(markdown)), page.file.src_uri)
