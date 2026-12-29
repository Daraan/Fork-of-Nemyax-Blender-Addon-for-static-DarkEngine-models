# Releases

A release is built by GitHub Actions from a tag, never on somebody's machine. One tag `vX.Y.Z` releases the add-on
and viewer2 together, from one commit. The workflow is `.github/workflows/release.yml`.

## What users get

| File | Content |
|---|---|
| `dark_bin-X.Y.Z-<commit>.zip` | The Blender extension, with the BSP core for Windows x64, Linux x64 and macOS arm64 |
| `viewer2-A.B.C-<commit>-win64.zip` | viewer2 for Windows |
| `viewer2-A.B.C-<commit>-linux-x64.zip` | viewer2 for Linux |
| `viewer2-A.B.C-<commit>-macos-arm64.zip` | viewer2 for Macs with Apple Silicon |
| `SHA256SUMS` | The SHA-256 sum of each zip |
| `attestation.sigstore.json` | The signed build attestation of the four zips |

`X.Y.Z` is the add-on's version. `A.B.C` is viewer2's own version. `<commit>` is the first 7 characters of the commit.

Every zip holds `build_info.json` (version, full commit, tag, link to the build run), `LICENSE` and
`THIRD_PARTY_LICENSES.txt`. Blender shows the commit in *Preferences > Get Extensions*, in the add-on's preferences.

Only Windows has been tried by hand. The Linux and macOS files pass the tests of the workflow, no more. viewer2 has
no tests on macOS. Only on Linux does a test open its window, on a virtual screen. To leave a platform out, remove its lines from the two
`matrix` lists and from `--require` in `release.yml`.

## Once, before the first release

These are repository settings. Only the maintainer can change them.

1. Turn Actions on: *Settings > Actions > General*. It was off on 2026-12-27.
2. Put the workflows on `main`. A manual run needs them there.
3. Recommended: turn on *immutable releases* (*Settings > General > Releases*). After publishing, nobody can change
   the files or move the tag.
4. Recommended: a tag ruleset for `v*` (*Settings > Rules*), so that only you can create or delete such tags.

## Cut a release

1. Commit everything to `main`. The `ci` workflow must be green.
2. Set `version` in `addon/dark_bin/blender_manifest.toml`. This is the release's version. The file name in the
   guide's [install steps](../guide/README.md#install) may need it too.
3. If viewer2 changed, set `version` in `tools/viewer2/Cargo.toml`, run `cargo build` there, and commit `Cargo.lock`.
4. Try the build on your machine (below).
5. Optional: a dry run on GitHub. *Actions > release > Run workflow*. It builds and tests everything and offers the
   files as `dry-run-files`. It makes no release and no attestation.
6. Tag and push:

   ```bash
   git tag -a v0.6.0 -m "0.6.0"
   git push origin v0.6.0
   ```

7. Wait for the run. It makes a **draft** release. Nobody else sees it.
8. Check the draft: four zips, `SHA256SUMS`, the attestation. Download one zip and
   [verify it](../guide/README.md#verify-your-download). Install it and try it.
9. Write what changed above the generated notes. For an add-on update, say: "Remove nothing, install the new zip over
   the old one." Then publish.

The tag must be `v` plus the manifest's version. Otherwise the run stops in its first job.

## Try it on your machine

In Git Bash, from the repository root, with `B45` and `B53` as in [Build, test, package](build-and-test.md):

```bash
python tools/release/release.py local --blender "$B45" --blender "$B53" --smoke
```

It builds the wheel, the extension zip and viewer2 for this machine only, and writes them with `SHA256SUMS` into
`dist/release`. `--smoke` installs the zip into a throwaway profile and runs the operator tests. Blender's real
settings stay untouched.

These files are not release files, and do not hand them out: compiled files in them contain paths of your machine,
with your user name. Their `build_info.json` has no build run, and a changed working tree gives
`-dirty` in the name.

## What the workflow does

| Job | Runner | Does |
|---|---|---|
| `version` | Linux | Tag against manifest |
| `test` | Windows, Linux | `ci.yml`: `tools/release/test.sh`; on Linux also a picture by viewer2 |
| `wheel` | Windows, Linux, macOS | Builds `darkbsp`, tests the built module |
| `extension` | Windows | Zips, validates with Blender 4.2.23, 4.5.18, 5.2.6 and 5.3.1, installs and tests in each |
| `viewer2` | Windows, Linux, macOS | `cargo build --release --locked`, zips |
| `publish` | Linux | `SHA256SUMS`, attestation, draft release |

- Only `publish` may write to the repository. It runs no code from the repository.
- No secrets are used.
- Actions are pinned by commit. Only GitHub's own actions are used.
- Windows builds use MSVC, the usual toolchain for Python modules. Local builds use GNU. viewer2 links the C runtime
  in, so users need no extra download.
- The Linux wheel is linked with zig for glibc 2.28, Blender's minimum. viewer2 for Linux needs glibc 2.35 or newer
  (Ubuntu 22.04), `libwayland-client`, and X11 or XWayland with OpenGL ([all](../guide/viewer2.md#linux)). Building it on Linux needs `pkg-config` and
  `libwayland-dev`.

## What the attestation proves

It is a signed statement: this file, with this SHA-256, came out of this workflow, in this repository, at this commit.
GitHub's runner identity signs it through Sigstore. For a public repository the statement is also written to a public
log. Artifact attestations are free for public repositories. A private repository needs GitHub Enterprise Cloud.

It does **not** prove:

- that the code is safe or correct
- that the commit was reviewed, or is on `main`
- anything about somebody who can push to the repository. They can change the workflow and get a valid attestation.
  The statement then points to their commit, which everybody can read.
- that the tools are clean. Rust, maturin, zig, Blender, the crates and the runner images are trusted. The build
  downloads them.

By GitHub's account this is SLSA Build Level 2. Level 3 would need the build in a separate reusable workflow.

The files are not signed for the operating system. Windows SmartScreen warns about `viewer2.exe`. macOS blocks it
until you remove the quarantine mark (`xattr -d com.apple.quarantine viewer2`).

## Rebuilding is not bit for bit

Building the same commit again gives other bytes, so other sums:

- zip files and wheels record the time of the build
- Windows programs carry a link time, and compiled files can contain paths of the build machine
- `build_info.json` names the build run
- runner images, MSVC and Apple's linker change without notice

Rust (1.100.1), maturin, zig, Blender and the crates (`Cargo.lock`) are pinned. To compare a rebuild, compare the
unpacked `.py` files. Git on Windows may have given yours other line endings than the release has.

So the attestation, not a rebuild, ties a file to its commit.

## When a build fails

- A download failed or a runner broke: open the run, *Re-run failed jobs*.
- "tag and blender_manifest.toml disagree": delete the tag, fix, tag again.
- A test or build failed: fix on `main`. If no release was published, delete the draft (if any) and the tag
  (`git tag -d v0.6.0; git push origin :refs/tags/v0.6.0`), then tag the fixed commit.
- If the release was published, never reuse its tag. Raise the version.
- "the working tree has changes": a build step wrote a file into the checkout. The message lists it.

## Yank a release

GitHub has no "yank".

1. Edit the release: put a warning and the reason at the top, and set *pre-release* so that it is not "latest".
   This works for immutable releases too.
2. If the files must not be used at all, delete the release. The name of an immutable release's tag cannot be used
   again.
3. Attestations outlive the release: a copy somebody kept still verifies. To stop that, delete them under
   *Actions > Attestations*. This cannot be undone, and the entry in the public log stays.
4. Release a fixed version.

## Keeping the pins up to date

| Pin | Where |
|---|---|
| Actions (commit and version comment) | `ci.yml`, `release.yml` |
| Rust | `RUSTUP_TOOLCHAIN` in both |
| maturin, zig | `pip install` lines in both |
| Blender versions and SHA-256 | `BLENDERS` in `tools/release/release.py`; sums from download.blender.org |
