---
name: blender-ui-video
description: Drive a real Blender window with simulated clicks, take screenshots and turn them into an MP4 with a painted mouse pointer and captions. Use for any video, clip, screencast, walkthrough or UI screenshot of this add-on in Blender (install, import, export, report, dialogs), for checking that a menu entry or dialog really shows up in the Blender UI, and whenever tools/docs_media/ui_capture.py needs a new scenario or new click positions.
---

# Videos and UI interaction with Blender

Blender has no screen recorder. A video here is a row of screenshots from a real window, with the pointer painted in:

| Step | Script in `tools/docs_media/` | Runs in |
|---|---|---|
| Click through the UI, save numbered PNGs and `SCENARIO_timeline.json` | `ui_capture.py` | Blender with a window |
| Paint pointer, click ring and caption; one PNG per frame | `ui_clip.py` | `blender -b` |
| Encode H.264 MP4 (Blender's own video output, no ffmpeg) | `encode_clip.py` | `blender -b` |

The exact commands for each existing scenario are in [docs/dev/docs-media.md](../../../docs/dev/docs-media.md). Read
it before running one. This file holds what you need to write or repair a scenario.

## Set up a run

- Use Blender 5.3. Screenshots from 4.5 are empty and grey unless Blender starts with `--gpu-backend vulkan`. A GUI flow
  is only verified on the version you captured. Say so when you report.
- Never use the user's real Blender profile. Point `BLENDER_USER_RESOURCES` at a throwaway folder, and `TEMP`/`TMP`
  too (session recovery goes there). Both are Windows paths (`cygpath -w`).
- Wipe the profile before **every** run. Blender saves preferences on quit, so a second run of an install scenario
  would find the add-on already installed.
- Start with `--enable-event-simulate --window-geometry 60 40 1280 800` and a `.blend` from a neutral folder such as
  `C:/Users/Public/dark_bin_demo/`. An empty profile shows the first-start window over
  everything, also with a file: send Esc first, as `steps()` in `ui_capture.py` does. Not with `-b`: no window, no
  screenshot.
- Put `timeout 540` in front, and run at most two at once: with a busy CPU a start alone can take a minute. If a script hangs, the window stays open.

For work without pictures (tests, building models, installing), use `blender -b --factory-startup
--python-exit-code 1 --python SCRIPT.py -- ARGS`. Without `--python-exit-code` a failing script exits 0.

## Write or repair a scenario

Click positions are pixels from the top left of the 1280 x 800 window at `ui_scale` 0.62 on a 200 % display. They
cannot be looked up through the API, so find them one click at a time: run, read the last PNG, measure the next
target, add it. `scripts/probe.py` does this without touching `ui_capture.py`:

```bash
"$B53" --enable-event-simulate --window-geometry 60 40 1280 800 "$DEMO/start.blend" \
  --python .claude/skills/blender-ui-video/scripts/probe.py -- "$(cygpath -m "$TEMP")/probe" '[[89,16],[153,323]]'
```

Each entry is a click; `[x, y, "m"]` only moves the pointer (opens a submenu); a negative `y` counts from the bottom.
It writes `probe_NN.png`, one per step, and `probe_00.png` before the first.

Behaviour that costs time if you do not know it:

- **A fresh window swallows the first clicks.** The button only highlights. Wait some ticks, then click twice on empty
  viewport and once on the first target, before the first real click.
- **Events need the timer.** Each `yield` in `tick()` lets Blender handle events and redraw. Move the pointer, yield a
  few times, press and release, then yield again before the screenshot. Menus can appear late.
- **Tooltips** cover what you want to show: `preferences.view.show_tooltips = False`.
- **Simulated double clicks do not count.** To open a folder in the file browser, set
  `area("FILE_BROWSER").spaces.active.params.directory` (bytes, with a closing slash).
- **One window only.** `preferences.view.preferences_display_type = "SCREEN"` and `filebrowser_display_type =
  "SCREEN"` open Preferences and the file browser inside the main window, so all frames have one size.
- **The file browser's left panel lists the user's own folders.** Set
  `area("FILE_BROWSER").spaces.active.show_region_toolbar = False` and wait for a redraw before any screenshot.
- A screenshot shows the state **before** the click that its `shot(...)` entry describes: `shot(caption, target)`,
  then `click(target)`.
- **A failed scenario exits 1.** `tick()` prints the traceback and ends Blender. Success also means
  `SCENARIO_timeline.json` exists (an older one is removed at the start).
- Verify with `assert` in the scenario, not only by eye: for example the add-on in `preferences.addons`, or
  `area("FILE_BROWSER").spaces.active.active_operator.bl_idname` for a dialog.

## Check the result

Read every screenshot before encoding. `scripts/contact_sheet.py` puts them all on one picture:

```bash
"$B53" -b --factory-startup --python-exit-code 1 --python .claude/skills/blender-ui-video/scripts/contact_sheet.py -- \
  "$SHOTS" "$SHOTS/sheet.png"
```

Look for: the wrong or a missing menu, leftover tooltips, a user name or private folder. Then read a few frames from
`ui_clip.py` to see pointer and caption. The pointer is painted, so the guide says so next to the video.

Python has no PIL or ffmpeg here. Use Blender (`imbuf`, `blf`, NumPy) for pictures; `simulate.py` has `pixels()` and
`write_png()`.

User guide videos go to `docs/guide/media/`, developer ones to `docs/dev/media/`.

---

<sup>Written from the sessions that made the UI clips and the install video (December 2026, Blender 5.3.1, Windows).
Other sessions may refine this skill: when something here is wrong, has changed or is missing, correct it in place.</sup>
