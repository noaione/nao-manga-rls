# Web UI

A lightweight, internet-exposable Web UI for nmanga covering the whole command surface — every panel,
not just the orchestrator. Upload pages, run one op or a pipeline, preview, and save the result
yourself. It is a thin HTTP shell over the same library functions the CLI already calls; it is not a
second implementation of them.

## Principles

- **No build step.** Plain HTML/CSS/JS under `nmanga/web/static/`, served as-is. No Node, bundler,
  or framework. A framework is only worth it if the editor later grows past a linear chain.
- **Standard library first.** SQLite (`sqlite3`) for users, workspaces and runs; no ORM, no Redis,
  no external queue. One process serves the app and runs one job at a time.
- **Optional and lazy.** Everything lives behind the `web` extra and imports FastAPI inside
  `nmanga.web`, exactly like the `gui` extra imports PySide6. `import nmanga` never pulls it in.
- **Library, not CLI.** The worker calls functions (`chapter_split`, orchestrator actions,
  `file_handler`), never click commands, so prompts and rich console stay out of the request path.
- **Never mutate the upload.** Every run writes to a per-run workspace folder; saving is an explicit
  download/export.

## Feature coverage

Every command becomes an **op**: a small adapter that validates input, takes a workspace folder, calls
the library, and streams progress. An op declares its input kind and whether it needs series/volume
context, so the UI can render it as a card, a form, or a pipeline node.

| Panel | Commands | What the WebUI adds |
| --- | --- | --- |
| Analyze | `analyze-peaks`, `analyze-shades`, `lookup`, `calc` | Read-only report views (tables/charts); `lookup`'s subcommands are tabs; nothing is mutated. |
| Auto Processing | `orchestra`, `autolevel2`, `autolevel3`, `autoposterize` | The pipeline editor, plus one-card presets for the autolevel/posterize batch runs. |
| ML Processing | `ort`, `torch`, `umzi` | Model conversion (`to-fp16`, `to-onnx`, `to-ummodel`), `backends`, ad-hoc `infer`/`peek`; admin-gated and long-running. |
| Archive Processing | `epub`, `pdf` | Archive-in/archive-out: EPUB `extract`/`merge-images`/`diff`/`render`, PDF `expand`/`wide`. |
| Release Management | `releases`, `releasesch`, `tag`, `rawtag`, `strip`, `shiftname`, `timewizard` | Naming/metadata ops; the series/volume panel supplies the `context` these need. |
| Packing Utilities | `pack`, `packepub`, `packcomment` | Archive outputs built from pages + context (filenames, tags). |
| Splitting Utilities | `autosplit`, `manualsplit`, `merge` | The visual chapter editor over `chapter_split`, plus chapter merge. |
| Image Utilities | `forcegray`, `posterize`, `posterize2`, `rescale`, `rescale2`, `jpegify`, `jxlify`, `spreads`, `optimize`, `mixmatch`, `imops` | Per-page ops, one form each, also draggable as pipeline cards. |
| Configuration | `config`, `install-completion`, `version` | CLI-only; the web app shows `version` in its footer and leaves config to the admin. |

## Modules

| File | What it adds |
| --- | --- |
| `nmanga/web/__init__.py` | FastAPI presence check; raises the same "install the extra" message as `nmanga.gui`. |
| `nmanga/web/cli.py` | `nmanga web serve` plus user management (`add-user`, `rotate-key`, `disable-user`). |
| `nmanga/web/app.py` | FastAPI app, routes, auth dependency, static mount, security headers, SSE. |
| `nmanga/web/auth.py` | Per-user keys (shown once, stored hashed), cookie + `Authorization: Bearer`. |
| `nmanga/web/db.py` | SQLite schema and helpers for users, workspaces, runs. |
| `nmanga/web/paths.py` | One safe-name/containment check for every client-supplied name. No FastAPI import. |
| `nmanga/web/ingest.py` | Upload quarantine; extracts archives with entry-count/size/ratio limits; writes a report. |
| `nmanga/web/runs.py` | Single-slot queue, child process per run, cancel/kill, log capture, disk/storage guards, per-step snapshots. |
| `nmanga/web/worker.py` | `python -m nmanga.web.worker run.json`; calls the library and emits progress events. |
| `nmanga/web/events.py` | Bridges `NMProgress`/console to JSON lines so runs are streamable; cancel-file check. |
| `nmanga/web/models.py` | Web-facing pydantic models; reuses the action models so `extra="forbid"` bounds apply. |
| `nmanga/web/ops/__init__.py` | Op registry; each op declares its inputs, outputs and whether it takes context. |
| `nmanga/web/ops/pipeline.py` | Turns an editor graph into an `OrchestratorConfig`, and back (round-trip with the CLI). |
| `nmanga/web/ops/split.py` | `autosplit`, `manualsplit`, `merge` over the `chapter_split` core. |
| `nmanga/web/ops/release.py` | `releases`, `releasesch`, `tag`/`rawtag`/`strip`, `shiftname`, `timewizard`; needs context. |
| `nmanga/web/ops/pack.py` | `pack`, `packepub`, `packcomment`; archive-out. |
| `nmanga/web/ops/image.py` | `forcegray`, `posterize`/`posterize2`, `rescale`/`rescale2`, `jpegify`/`jxlify`, `spreads`, `optimize`, `mixmatch`, `imops`. |
| `nmanga/web/ops/archive.py` | `epub` (extract, merge-images, diff, render) and `pdf` (expand, wide). |
| `nmanga/web/ops/ml.py` | `ort`/`torch`/`umzi` conversions, backend listing, ad-hoc `infer`/`peek`; admin-gated. |
| `nmanga/web/ops/analyze.py` | `lookup`, `calc`, `analyze-peaks`, `analyze-shades`; reports, no mutation. |
| `nmanga/web/preview.py` | Server thumbnails (gambaran, cached) plus `preview-backup` and `page-versions` lookup. |
| `nmanga/web/static/` | `index.html`, `app.js`, `app.css`, `pipeline.js` (the drag chain), `preview.js`, `preview-resize.js` (worker). |
| `pyproject.toml` | `web = ["fastapi", "uvicorn", "httpx"]` (httpx only for the tests). |

## Orchestration editor (one op)

Most ops are a single card with a form. The orchestrator is the one that gets a full editor, and it is
a **per-folder linear chain**, because that is what the engine is: `OrchestratorConfig.actions` is an
ordered list and `_run_volume` walks it in order.

- One **source** node (uploaded volume folder) and one **sink** node (output folder + Save).
- Each action is a draggable card; its form is generated from `orchestrator.jsonschema`.
- Reordering the cards reorders `actions`; the JSON stays the source of truth, so the editor and the
  CLI read and write the same config.
- **Run to here** runs `actions[:n]`, so an intermediate result can be previewed before continuing.
- Disabling a card adds a `SkipActionConfig` for that `kind-n` step for the current volume.

### Two input kinds

Not every action fits the folder wire. Nodes declare which inputs they need:

- **`pages`** — the working folder. Used by the per-page actions (denoise, upscale, level, posterize,
  optimize, jpegify/jxlify, color detect).
- **`context`** — series and volume metadata. Required by `rename` (needs `volume.chapters` and the
  series title/publisher/credit), `shiftname` (title fallback), `tagging` and `pack`.

The `context` input is fed by the source node's series/volume panel, not by another image node. A card
that needs it shows a small "needs series info" badge; the same panel populates the fields the CLI
would read from `OrchestratorConfig` and `VolumeConfig`. Structural actions (`spreads`, `pack`) also
take `pages` but read `context` for page numbering and filenames.

## Ports the UI must not fake

- The wire between nodes is **one folder of pages**, so there are no per-image typed ports. Drawing
  separate image/list tensors would be cosmetic and misleading.
- `color_detect` feeds later nodes through shared `WorkerContext.detected_colors`, an implicit edge.
  Show it as a note on the card, not a draggable wire.
- `change_cwd` shifts the working folder; model it as a source-like node, not a pass-through.

## Preview, HiDPI and comparison

Display resizing is not the `rescale` op; nothing in this section writes a file. It is about drawing a
page at the right number of **device** pixels and letting the user compare versions.

### Device-pixel-correct preview

- `density = devicePixelRatio * visualViewport.scale`; `scale = min(1, vw*density/w, vh*density/h)`.
  Render at `w*scale × h*scale` device pixels and set the CSS box to `devicePx / density`, so a HiDPI
  or browser-zoomed screen gets a crisp page instead of an upscaled blur. The `min(1, …)` stops a small
  page being stretched past its natural size.
- Re-run sizing on `ResizeObserver` and on density change
  (`matchMedia("(resolution: <dppx>)")`), so moving the window to another display or zooming the
  browser re-renders instead of keeping a stale bitmap.
- Downscale off the main thread and cache the decoded source per pane. Default to
  `createImageBitmap(blob, {resizeWidth, resizeHeight, resizeQuality: "high"})` — native, no assets.
  A worker with squoosh-resize WASM (Lanczos for color, Mitchell for grayscale, `linear` for
  grayscale) is the optional upgrade for line art. Keep only the newest request per pane so dragging
  a window edge does not queue dozens of resizes.
- Do not lean on CSS scaling: use `image-rendering: auto`; `pixelated`/`crisp-edges` make manga look
  worse. Reuse the decoded bitmap across zoom steps and re-resize only when the device-pixel size
  actually changes.

### Before/after

- Three modes: single, side-by-side, and a slider overlay; a draggable divider drives
  `clip-path: inset(...)` on the "before" layer. Both panes share zoom and scroll so the divider lines
  up. Keyboard: arrows/PageUp/PageDown/Home/End on the divider, `c` toggles compare.
- The server supplies the pair: `preview-backup?path=` maps an output page to its source version, and
  `page-versions?path=` lists the other versions to pick from.
- nmanga has no `backup/` step convention today, so a run writes a deterministic snapshot per step
  (`steps/<kind-n>/`, hardlinks where possible) and keeps the upload immutable. That gives before/after
  against the upload *and* any two steps, which the orchestrator editor can drive directly.

### Server thumbnails vs client preview

- Grids and lists get a cached `/thumb` (gambaran `open_image` + `thumbnail`/`resize`, AREA for strong
  downscales, written to `thumbs/`), so a page is never downloaded to fill a 200 px cell.
- The large preview gets the original `/file` and is resized client-side to viewport × density. Server
  CPU stays off the zoom path and nothing is re-encoded on every resize.

## Extras and limits

`web` is opt-in and never a default group. Runtime is FastAPI + uvicorn + `sqlite3` only. Uploads are
bounded (storage per user, megapixels/side, entry count/size/ratio, disk reserve) before anything is
written; the preview/thumbnail decode uses the same megapixel cap rather than the CLI's much larger
`MAX_IMAGE_PIXELS`. Runs stay single-slot because the GPU/ONNX state is the bottleneck.

## Internet exposure

Exposure is the security envelope, not the framework: auth is mandatory (no anonymous mode), every
client path goes through `paths.py`, uploads land in quarantine first, and the app runs behind a TLS
reverse proxy with security headers and a strict CSP. Do not bind uvicorn to a public interface
directly.

## Phases

1. Skeleton: extra, `web` command group, app, SQLite, auth, paths, security headers.
2. Runner: queue, child process, cancel, JSON-line progress, quarantine ingest.
3. Op registry: one adapter per feature area, with single-card forms for the image ops.
4. Editor: source/sink, draggable chain from the schema, run-to-node, HiDPI preview with before/after, manual save.
5. Release tooling: release/pack/tag forms, then the visual chapter/merge editor.
6. Hardening and tests: traversal, archive limits, auth, and the no-GPU test rule.

## Out of scope for v1

- Branching/merging graphs and per-image ports; these need a different execution engine, not a UI.
- Concurrent runs of more than one job.
- A frontend build step or a JS framework.
- CLI-only commands (`config`, `install-completion`, `simulate-progress`) stay in the CLI.
