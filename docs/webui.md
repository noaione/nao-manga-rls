# Web UI

A lightweight, internet-exposable Web UI for nmanga covering the whole command surface — every panel,
not just the orchestrator. Upload pages, run one op or a pipeline, preview, and save the result
yourself. It is a thin HTTP shell over the same library functions the CLI already calls; it is not a
second implementation of them.

## Principles

- **No build step.** `htmy` components render HTML on the server and HTMX swaps fragments; the only
  client JS is the HiDPI preview and the vendored `htmx.min.js`. No Node, bundler, or SPA framework.
- **Standard library first.** SQLite (`sqlite3`) for users, workspaces and runs; no ORM, no Redis,
  no external queue. One process serves the app and runs one job at a time.
- **Optional and lazy.** Everything lives behind the `web` extra and imports FastAPI inside
  `nmanga.web`, exactly like the `gui` extra imports PySide6. `import nmanga` never pulls it in.
- **Library, not CLI.** The worker calls functions (`chapter_split`, orchestrator actions,
  `file_handler`), never click commands, so prompts and rich console stay out of the request path.
- **Never mutate the upload.** Every run writes to a per-run workspace folder; saving is an explicit
  download/export.
- **Server-rendered, not an SPA.** A page request renders the active view; the signed-in shell does not
  exist in the document before login, and HTMX fetches only the fragments it swaps.
- **HTMX + `htmy`.** `fasthx.htmy.HTMY` provides the render context, `htmy[rs]` accelerates the
  renderer, and the JSON API stays for scripts and tests.
- **Versioned schema.** `nmanga/web/migrations.py` owns every schema change; each step runs once and
  is recorded in `PRAGMA user_version`.

## Rendering

- **Components.** `nmanga/web/components.py` builds the page with `htmy`; `views.py` is the router.
  `fasthx.htmy.HTMY` supplies the request/app context, and `htmy[rs]` transparently accelerates tags.
- **Partials.** Workspaces, pages, analysis, pipeline, runs and settings return fragments; HTMX swaps
  them into place. The run panel is the exception: the server-rendered fragment is the first paint and
  the final word, and everything in between arrives on a WebSocket (see below). Terminal runs fire
  `pages-changed`.
- **No app shell before login.** `GET /` renders either setup or login. The shell only exists after a
  valid session, so there is no hidden signed-in DOM to leak.
- **JS.** ES modules under `static/js/`, loaded as one `type="module"` entry (`app.js`) that imports
  the rest: `core.js` (toast, form POST), `pages.js` (drop-to-upload), `input.js` (folder picker),
  `graph/` (canvas view, dragging, palette), `preview.js` (+ `preview-worker.js`) and `run.js`
  (live run panel). Static files are served with `cache-control: no-cache`, so a module edit is picked
  up on reload. Everything else is server-rendered.

## Feature coverage

Every command becomes an **op**: a small adapter that validates input, takes a workspace folder, calls
the library, and streams progress. An op declares its input kind and whether it needs series/volume
context, so the UI can render it as a card, a form, or a pipeline node.

| Panel | Commands | What the WebUI adds |
| --- | --- | --- |
| Analyze | `analyze-peaks`, `analyze-shades`, `lookup`, `calc` | Page sizes, non-gray, broken-page and color reports for the selected folder; Color uses the goresan pack from `--color-model`. |
| Auto Processing | `orchestra`, `autolevel2`, `autolevel3`, `autoposterize` | The op chain editor: autolevel (with the book peak) or a manual level, posterize, deblur, rescale, grayscale, encoders and optimize. |
| ML Processing | `ort`, `torch`, `umzi` | Model conversion (`to-fp16`, `to-onnx`, `to-ummodel`), `backends`, ad-hoc `infer`/`peek`; admin-gated and long-running. |
| Archive Processing | `epub`, `pdf` | The EPUB tool renders a spine into pages and diffs two books; the PDF tool widens cropped spreads; `extract`/`merge-images` stay CLI-only. |
| Release Management | `releases`, `releasesch`, `tag`, `rawtag`, `strip`, `shiftname`, `timewizard` | The Release page holds the fields and does the renaming, tagging and stripping; `releases`/`timewizard` stay CLI-only. |
| Packing Utilities | `pack`, `packepub`, `packcomment` | Archive outputs built from pages + context (filenames, tags). |
| Splitting Utilities | `autosplit`, `manualsplit`, `merge` | The visual chapter editor marks boundaries and splits into folders; `autosplit` heuristics stay CLI-only. |
| Image Utilities | `forcegray`, `posterize`, `posterize2`, `rescale`, `rescale2`, `jpegify`, `jxlify`, `spreads`, `optimize`, `mixmatch`, `imops` | Covered by the op chain where an equivalent exists; the rest are still CLI-only. |
| Configuration | `config`, `install-completion`, `version` | CLI-only; the web app shows `version` in its footer and leaves config to the admin. |

## Modules

| File | What it adds |
| --- | --- |
| `nmanga/web/__init__.py` | Package marker; FastAPI is imported by `serve`, never by the CLI import path. |
| `nmanga/web/cli.py` | `nmanga web serve` plus user management (`add-user`, `rotate-key`, `disable-user`, `remove-user`). |
| `nmanga/web/app.py` | FastAPI app, JSON API, auth dependency, security headers, CSRF, router/static mounts. |
| `nmanga/web/components.py` | `htmy` components for layout, auth, shell, pages, pipeline, runs, settings and preview. |
| `nmanga/web/views.py` | Server-rendered HTMX pages and fragments; auth/setup, workspaces, upload, runs, settings. |
| `nmanga/web/storage.py` | Upload, archive extraction, page listing, thumbnails and bulk zips. |
| `nmanga/web/volumes.py` | Scanning and validating admin-supplied local input/output folders; recursive subfolders become volumes. |
| `nmanga/web/auth.py` | Per-user keys (shown once, stored hashed), cookie + `Authorization: Bearer`, login throttle. |
| `nmanga/web/db.py` | SQLite helpers for users, workspaces (including the pipeline draft) and runs. |
| `nmanga/web/migrations.py` | Versioned schema migrations tracked in `PRAGMA user_version`. |
| `nmanga/web/asgi.py` | App factory for `uvicorn --reload`, built from the CLI's `runtime.json`. |
| `nmanga/web/paths.py` | One safe-name/containment check for every client-supplied name. No FastAPI import. |
| `nmanga/web/maintenance.py` | Storage accounting and the idle-workspace sweep. |
| `nmanga/web/settings.py` | Server limits and proxy settings. |
| `nmanga/web/runs.py` | Single-slot queue, child process per run, cancel/kill, log capture. |
| `nmanga/web/worker.py` | `python -m nmanga.web.worker job.json`; calls the library and emits progress events. |
| `nmanga/web/events.py` | Bridges the orchestrator terminal to JSON lines so runs are streamable. |
| `nmanga/web/ops/__init__.py` | Re-exports the registry and runner. |
| `nmanga/web/ops/base.py` | The op contract: `PixelOp`, `FolderOp`, params, prepass, page writing. |
| `nmanga/web/ops/registry.py` | The op catalog and step validation. |
| `nmanga/web/ops/pipeline.py` | Runs the steps over `output/`: prepass, then page by page. |
| `nmanga/web/ops/leveling.py` | `autolevel`, with the book-peak prepass. |
| `nmanga/web/ops/image.py` | `posterize`, `rescale`, `force_gray`. |
| `nmanga/web/ops/encode.py` | `jpegify`, `jxlify`. |
| `nmanga/web/ops/optimize.py` | `optimize`, the folder step. |
| `nmanga/web/ops/spreads.py` | `spread_split` (page → two pages) and `spread_join` (facing pages → one spread). |
| `nmanga/web/ops/analyze.py` | Read-only page sizes, non-gray and broken-page reports. |
| `nmanga/web/static/` | `app.css`, the `js/` module tree (`app.js` entry, `core.js`, `pages.js`, `input.js`, `graph/`, `preview.js`, `preview-worker.js`), and the vendored `vendor/htmx.min.js`. |

Everything else lives outside the op catalog on purpose: the release, chapter and EPUB/PDF work are
one-off folder jobs under **Tools**, ML has no model to verify with, and packing stays in the CLI.

## The op model

A pipeline is a **graph**, not a list. Steps are ops, and an op declares its arity:

- **PixelOp** — image in, image out (`apply`), with an optional `prepare` pass over the folder.
- **FolderOp** — works on the folder as a whole (`optimize`).
- **SplitOp** — one input, two outputs (`color_detect` → Gray, Color).
- **MergeOp** — two inputs, one output (`merge`).

Both declare a pydantic `params` model; its JSON schema drives the node form, so a new op needs no
frontend work.

### Edges are folders

Each edge owns a folder under `work/edges/`. A node reads the folder of the edge on each input and
writes fresh folders for its outputs, so a split really branches and a merge really joins. An output
port may feed several inputs (a branch can read the same pages twice); an input port takes exactly one
edge. Every page is copied between edges, so a branch never steals pages from its sibling.

### The prepass

A pixel op may implement `prepare(paths, params, ctx)`, which runs once over the whole folder before
any page is touched. `autolevel` uses it to read every page's black peak and reuse the book's; every
other op skips it, so nothing pays for a bulk pass it does not need.

### Editing

- Nodes are laid out in columns by their distance from the input, and wires are drawn from the edge
  list.
- The canvas is a pannable, zoomable world: drag empty space (or the grid) to pan, use the wheel or the
  `-`/`+` buttons to zoom around the cursor, and **Fit** to frame the graph. Coordinates can go
  negative, so nodes can be placed anywhere. The view is remembered per workspace.
- Drag a node by its header to move it; the position is saved with the graph.
- Drag a wire from an output chip onto an input's drop target to connect it. An input accepts one wire,
  so dropping replaces what was there.
- Add a step by clicking a palette chip, or by dragging it onto the canvas to drop it where you
  want. Either way the node starts **detached**, so wire it in yourself.
- The graph is validated leniently while editing (cycles and unknown kinds are refused) and strictly on
  run, where every port must be connected.

### Ops today

| Op | Arity | Notes |
| --- | --- | --- |
| `autolevel` | 1 → 1 (+ prepass) | book peak, peak offset, skip-white, optional grayscale |
| `manual_level` | 1 → 1 | fixed black and white points plus gamma, the same on every page |
| `posterize` | 1 → 1 | automatic bit depth or a fixed one, PNG out |
| `deblur` | 1 → 1 | goresan `deblur`: deconvolution or edge-masked sharpening, radius, strength, iterations, threshold, overshoot |
| `rescale` | 1 → 1 | mode + kernel, reuses `nmanga.resizer` |
| `force_gray` | 1 → 1 | every page, or only colored ones |
| `jpegify` | 1 → 1 | JPEGify: quality, optional progressive scan search |
| `jxlify` | 1 → 1 | JXLify: distance + effort, provenance stamped |
| `avifify` | 1 → 1 | AVIFify: libaom (default) or maroontree, quality, speed, chroma |
| `webpify` | 1 → 1 | WEBPify: libwebp quality or lossless, method, preset, alpha quality |
| `pngify` | 1 → 1 | PNGify: deflate level, row filter, optional ultra-fast mode |
| `optimize` | 1 → 1 (folder) | lossless rewrite, optional aggressive mode |
| `color_detect` | 1 → 2 | goresan pack from Settings; ports are Gray and Color |
| `merge` | 2 → 1 | joins two branches, keeping the first of any duplicate name |
| `spread_split` | 1 → 2 | every spread becomes two pages named `<stem>-1`/`<stem>-2`; reading direction and discarded gap |
| `spread_join` | 1 → 1 | pairs facing pages back into spreads with `detect_spreads` |

An encoder decides its own format (`jpegify` writes JPEG whatever the input was). Everything else that
writes pixels has a `format` field — `png` by default, `keep` to stay in the input's own format, or
`jpg`/`webp`/`jxl` — so a chain of pixel ops never re-encodes a JPEG page at every step and loses a
generation each time. `posterize` converts its indexed output to real pixels before handing it to a
lossy encoder.

ML ops (denoise/upscale) are the next addition: they fit the same contract, with the session built in
`prepare()`.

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

- Three modes: the output page, the input page, or a slider overlay where the before layer is
  clipped with `clip-path: inset(...)` at the wiper's position. **Input**/**Output** (or `s`) swaps
  which single page is shown, for comparing without the wipe; **Compare** turns the wipe on and off.
- The wiper sits inside the page box, so it stays glued to the image while zooming and panning. Drag
  the line to move it; double-click it, press **Centre**, or press `Shift+C` to bring it to the
  middle of what is on screen — the page's middle is often off-view once zoomed in.
- Wheel zooms about the pointer, `+`/`-` zoom about the centre, **Fit** resets zoom and pan, **1:1**
  shows actual pixels, and dragging the stage pans (clamped to the page edges). The page is repainted
  at the final zoom once a gesture settles, so zooming stays smooth on large scans. The page box
  follows the page being shown, so a portrait input inside a wide output still fits when flipped.
  Keyboard: `+`/`-` zoom, `0` fit, `1` actual pixels, `c` compare on/off, `Shift+C` centre the wipe,
  `s` swap pages, `Esc` close. Each button carries its key (`Fit 0`, `Compare C`, …) so the
  shortcuts are visible without a legend.
### Page identity

- Every page has a stable id (`p` plus a hash of the name it was uploaded under). Folders store pages
  as `<id>.<ext>` and keep a `_pages.json` manifest of id to display name, so a page keeps its
  identity through an op that changes its extension (`jpegify` writes `.jpg`) or its name.
- Everything that addresses a page — thumbnails, the preview, the source switcher — goes by id, and
  the display name is only what the user sees. That is why a `.jpg` output still lines up with the
  `.png` step it came from.
- Local folders (read-only, chosen by an admin) have no manifest and must not be written to, so
  their ids are derived from the file name the same way (`page_id(name)`) — short, stable, and
  independent of where the folder lives. Both modes therefore address pages by id only; a file name
  never appears in a link.
- A run normalises what it touches: staging a volume copies each page to `<id>.<ext>` and writes the
  manifest, and every op writes through the same rule, so a local page keeps its id from Input
  through each step to Output.

### Tools

Release naming, chapter splitting and EPUB work are one-and-done jobs over a folder on this machine,
so they live under **Tools** (`/tools`) rather than inside a workspace, and they keep no state between
visits. Each takes the folder to work on and the folder to write into, and both fields have the
server-side folder browser. They are admin-only, like every other feature that touches local paths.

- **Release** — series, title, volume, chapter, tags, email and a name template, previewed per page
  before anything is written, then applied to the page names, published as real files into a target
  folder, tagged, or stripped.
- **Chapters** — *Suggest starts* guesses the boundaries from the page numbers (a chapter restarts
  its folio, so a page numbered at or below the one before it starts a new chapter; unnumbered covers
  are skipped). Load a folder and the pages appear as a strip with the boundary *between* two
  pages as the control: click a dashed gap to start a chapter there, and the pages that open one get
  an accent edge and a `Chapter NN` badge. The ranges update as you mark, and splitting writes one
  folder per chapter; the source folder is only read.
- **EPUB** — render a book's spine into pages (image-only pages are copied, the rest are screenshotted
  with Playwright), extract a book into a folder to inspect or edit, and diff two EPUBs with the
  changed pages and entries listed.
- **PDF** — widen the pages whose crop box is much narrower than their media box, which is what a
  spread cropped to a single page looks like.

### Progress and page stats

- A run reports two gauges — steps done, and the pages of the step in flight — plus what the pages
  weighed coming in and going out, with the percentage. Below them, the last pages handled show their
  own before/after size and change, so an encoder can be judged from the run panel.
- Those rows are grouped under the step that made them, named by the op's title (`Posterize`,
  `JPEGify`, or the `Input`/`Output` nodes). Two steps touch the same pages, so a size only means
  something next to the step that produced it; the page carries the titles in `#op-titles` so the live
  rows read the same as the rendered ones.
- Those numbers stream. Opening a workspace opens one socket to `GET /app/ws/<id>/run/stream`; it
  stays open for as long as the page lives, and the header shows `Live` or `Offline · retrying` next
  to the workspace actions. The cookie is checked and the workspace must be yours, otherwise the
  socket closes with `4403`.
- The socket replays the last 500 events of the newest run first, so a reload or a reconnect lands on
  the current state, then forwards each step, page and log event as the worker writes it. `run.js`
  keeps the panel in step and repaints at most once per animation frame (a timer in a background tab,
  where animation frames stop). When a terminal state arrives it fetches `/app/runs/<id>` once so the
  buttons (`Run again`, `Reset`) and any error come from the server.
- Both ends keep it alive: the server sends `{"type":"ping"}` every 15 s while the workspace is quiet
  and reads the socket so a close is noticed at once, and the page pings on the same interval and
  reconnects if 45 s pass without a word. That is what keeps a proxy from dropping an idle
  connection. `websockets` (in the `web` extra) is what lets uvicorn speak the protocol at all.
- Nothing depends on the socket for correctness: renaming a page, cancelling, or the run finishing
  still fire `pages-changed` from the routes.

### Filmstrip

- The preview carries the folder as a strip of thumbnails along the bottom; the current page is
  outlined and clicking any other swaps it in place, keeping the zoom and the wipe.

### Editing pages

- Each page card shows its tools on hover: move earlier or later (which swaps the two pages' names, so
  the order on disk is the order you see), rename through the browser prompt, or delete. Renaming
  writes the page name map, so ids and previews keep working.

### Run history

- `/app/ws/<id>/history` lists the last thirty runs of that workspace with their state, step count and
  the node they ran to, shows any run's log, and can put that run's graph back into the pipeline. It
  only ever restores the graph: pages, snapshots and output are cleared between runs.

### Steps and paging

- Every node's output is kept (`steps/<node>-<port>/`, hardlinked where the filesystem allows), so
  the pages panel can show **Uploaded**, **Output** or any step of the last run by name. Previewing a
  step compares it against the matching upload page, so you can see what each op actually changed.
- A node's `▶` runs the graph up to that node only, which is how you check one step without waiting
  for the rest; the run row shows which node it stopped at.
- A node's `○` mutes it: the muted step passes its pages straight through instead of running, so you
  can compare with and without it without rewiring.
- In the preview, `[`/`]` (or the `‹`/`›` buttons, or the arrow keys) page through the current folder
  without closing, carrying the zoom and wipe mode over and centring the new page.
- The bar also lists every folder that holds the current page — **Input**, each step, **Output** last —
  so you can jump from the upload to any step of the same page (click, or `{`/`}`) without going back
  to the pages panel.

- The server supplies the pair: the output page and the matching upload page, carried on the modal's
  data attributes and loaded by `preview.js`. Opening the modal locks page scrolling; closing it
  restores the scroll position.
- The upload stays immutable and the run publishes into `output/`. Each step also keeps its own
  pages (`steps/<node>-<port>/`, hardlinked where possible), so the source switcher can compare the
  upload against any step, not only the final output.

### Server thumbnails vs client preview

- Grids and lists get a cached `/thumb` (gambaran `open_image` + `thumbnail`/`resize`, AREA for strong
  downscales, written to `thumbs/`), so a page is never downloaded to fill a 200 px cell.
- The large preview gets the original `/file` and is resized client-side to viewport × density. Server
  CPU stays off the zoom path and nothing is re-encoded on every resize.

## Extras and limits

`web` is opt-in and never a default group. Runtime is FastAPI + uvicorn + `sqlite3` + `fasthx[htmy]`
+ `htmy[rs]` + `python-multipart`; HTMX is vendored under `static/vendor/` so the CSP stays
`script-src 'self'`. The JSON API remains for scripts and tests; the browser uses server-rendered
pages and HTMX partials. Uploads are
bounded (megapixels/side, entry count/size/ratio), and `--max-storage-gb`, `--max-workspaces` and
`--ttl-hours` cap a user's storage, workspace count and idle lifetime; pass `0` to disable any of them.
The sweep deletes idle workspaces every ten minutes. The preview/thumbnail decode uses the same
megapixel cap rather than the CLI's much larger `MAX_IMAGE_PIXELS`. Runs stay single-slot because the
GPU/ONNX state is the bottleneck.

`--color-model path.mclrpack` enables the Analyze → Color report through the goresan native
kernel; `--color-fast` (on by default) asks for its fast algorithm and `--color-threads` sets how
many pages classify at once. The pack loads once and stays cached.

## Internet exposure

Exposure is the security envelope, not the framework: auth is mandatory (no anonymous mode), every
client path goes through `paths.py`, uploads are validated before use, and the app runs behind a TLS
reverse proxy with security headers and a strict CSP. Do not bind uvicorn to a public interface
directly.

Behind that proxy, pass `--trust-proxy` so the login throttle keys on `X-Forwarded-For` and the cookie
turns `Secure` when `X-Forwarded-Proto: https`. Cookie-authenticated writes need the `X-Nmanga: 1`
header (the page sends it), which blocks cross-site form posts; Bearer-token scripts are exempt.

## First run

With no users in the database, the page shows the setup card instead of the login form. It creates the
first admin and shows the key once; later visits use the normal login with that key.

## Settings

An admin gets a **Settings** page at `/app/settings`: the goresan color pack, fast/threads, per-user
storage, workspace count and idle TTL. Saving writes `settings.json` next to `web.sqlite3` and applies
at once; `0` disables a limit. The `serve` flags seed a fresh data folder, while `--trust-proxy` and
`--secure-cookies` stay on the CLI because they describe how the process is exposed. Non-admins are
redirected to `/app`, and `/api/settings` stays available for scripts.

## Local folders

A workspace reads either its uploads or **folders on the machine running the server**. Local mode is
admin-only, because it reaches the host filesystem:

- **Both folders are required.** Point at an input folder and an output folder; the run writes into the
  output folder, not into the workspace. There is no upload, download or preview in this mode.
- **Browsing the server.** A browser never reveals an absolute path, so `webkitdirectory` can only
  upload files, not name a folder the server should read. Paths are therefore typed, or picked with
  **Browse**, which lists the server's directories (admin-only, home folder to start).
- **Recursive volumes.** With *each subfolder is its own volume* on, every folder under the input root
  that holds pages is one volume, processed by the same graph and written to the matching subfolder of
  the output root. The input folder itself is included when it holds pages.
- **The source is never modified**: pages are copied into the run folder first, and each volume's
  output folder is replaced as a whole.
- The input panel lists each volume with its input and output page counts.
- Paths must be absolute, the output must differ from the input, and both must be folders (the output
  may not exist yet).

Only an admin can set them; members always run from uploads.

## Development

`nmanga web serve --reload` restarts when anything under `nmanga/` changes (including the CSS and JS,
via `watchfiles`), rebuilt through `nmanga/web/asgi.py` from the `runtime.json` the CLI writes. Running
jobs are stopped by the restart, so it is a development mode, not a production one. Static URLs carry
the file's mtime, so a CSS or JS edit is never served stale.

Schema changes belong in `migrations.py`: append a `Migration` with the next version and restart the
server; existing databases apply only the missing versions, each in its own transaction.

## Phases

1. Skeleton: extra, `web` command group, app, SQLite, auth, paths, security headers.
2. Runner: queue, child process, cancel, JSON-line progress, quarantine ingest.
3. Op registry: one adapter per feature area, with single-card forms for the image ops.
4. Editor: source/sink, schema-rendered chain with ↑/↓ reordering, HiDPI preview with before/after, manual save.
5. Release tooling: release/pack/tag forms, then the visual chapter/merge editor.
6. Hardening and tests: traversal, archive limits, auth, and the no-GPU test rule.

## Pending

Known gaps, none of them blocking work today:

- **Runs are serialised.** `RunManager` consumes one queue with one worker (`nmanga/web/runs.py`), so a
  second user's run waits at `queued` until the first finishes, and the panel never says where it is.
  Needs a settings-driven concurrency cap and a queue position; this is the one that matters on a
  shared instance.
- **The pages panel renders every card.** `pages_fragment` emits one thumbnail per page with no
  `loading="lazy"` and no windowing, so a 300-page volume asks for 300 thumbnails on load.
- **A past run keeps its graph and log, not its numbers.** The events file survives under the run
  folder, so the per-page size table (and its step headings) could be shown for any run in
  `/app/ws/<id>/history`.
- **Nothing warns before the TTL sweep deletes a workspace.** `cleanup_expired` drops a workspace left
  idle for longer than the setting; the workspace header could say when that lands.
- **No ML op in the graph.** Denoise and upscale have an admin-only panel (`ort`, `torch`, `umzi`), but
  they are not ops, so a run cannot denoise a page: they fit the same contract with the session built
  in `prepare()`, and until then the whole ML path is unverified here, since there is no model file or
  GPU to test one with.

## Out of scope for v1

- Branching/merging graphs and per-image ports; these need a different execution engine, not a UI.
- A frontend build step or a JS framework.
- CLI-only commands (`config`, `install-completion`, `simulate-progress`) stay in the CLI.
