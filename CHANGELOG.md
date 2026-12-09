# Changelog

## Unreleased

**New Features**
- Web UI live run panel — each workspace page keeps one WebSocket open and step, page and log events arrive as the worker reports them, so the gauges, the per-page size table and the log move without a fragment fetched every second; the header shows `Live` or `Offline · retrying`, both ends ping every 15 s so a proxy leaves an idle connection alone, and a dropped connection reconnects and replays
- Web UI run panel — the per-page size rows are grouped under the step that made them, named by the op's title, because two steps touch the same pages and the sizes were indistinguishable; a finished run also offers `Run again` instead of only `Reset`, since a run replaces the output folder anyway
- `nmanga web` — a server-rendered Web UI (FastAPI + HTMX + `htmy` with the Rust accelerator): first-run admin setup, admin settings, workspaces, uploads, a per-workspace pipeline draft, HTMX run progress, page analysis (sizes, non-gray, broken, color) and a HiDPI before/after preview
- Web UI admin and limits — `nmanga web add-user --admin` and `set-admin`; storage, workspace, TTL and goresan color-pack settings are editable from the admin panel and persisted in `settings.json`
- Web schema migrations — versioned migrations tracked in `PRAGMA user_version`, so an existing Web UI database upgrades in place instead of being recreated
- Web UI op chain — steps are image-in/image-out ops rather than orchestrator actions, so a run is a plain page-by-page chain; autolevel reads every page's peak first and reuses the book's peak, which is the only op that needs a prepass
- Web UI node graph — the chain became a graph with per-edge folders, so `color_detect` can split pages into gray and color branches that run different ops and merge back; nodes are dragged into place and wired by dragging from an output onto an input
- Web UI local folders — a workspace can read a folder on the server instead of uploads, writing to an output folder you name; with recursion each subfolder is its own volume, so a series tree is processed in one run
- Web UI canvas — pan, wheel/button zoom with fit, draggable nodes with saved positions, and palette ops dropped straight onto the canvas
- Web UI spread ops — `spread_split` turns each spread into two pages on two outputs and `spread_join` pairs facing pages back into one, so spreads are handled inside a run instead of a separate CLI pass
- Web UI local preview — pages read from a local folder get thumbnails, the preview modal and the analysis reports, each per volume and compared against the same page of that volume's input folder
- Web UI wire detach — connected inputs show the source wire and an `×` that removes just that wire, instead of deleting the node to re-wire it
- Web UI preview controls — the preview zooms about the pointer with `+`/`-`/`1:1`/Fit and pans by dragging, and the comparison line follows the image so you can drag it anywhere or send it back to the middle, instead of picking between two fixed sizes
- Web UI preview compare modes — `Input`/`Output` (or `s`) flips between the two pages for a straight A/B look, `Compare` (or `c`) turns the wipe on and off, and `Centre` (or `Shift+C`, or a double-click on the line) lands the wipe at the middle of the visible area rather than the page's middle, which is off-screen once you zoom or pan
- Web UI preview shortcuts — every preview button shows its key (`Fit 0`, `1:1 1`, `Compare C`, `Input S`, `Centre ⇧C`, `Close Esc`), so the keys are discoverable instead of folklore
- Web UI step previews — every node's output is kept and the pages panel can show any step of the last run, so a change can be traced to the op that made it instead of only comparing upload with the final page
- Web UI run to here — a node's `▶` runs the graph only up to that node, so one step can be checked without waiting for the rest
- Web UI mute a step — a node's `○` passes its pages through untouched, for comparing a run with and without that op without rewiring
- Web UI preview paging — `[`/`]` and the `‹`/`›` buttons move through the folder without closing the viewer, keeping the zoom and the wipe while the new page is centred (the previous page's pan used to follow it and strand it off-screen)
- Web UI preview sources — the viewer lists every folder that holds the page (Input, each step, Output last) so you can jump straight from the upload to a step, and the pages picker is a styled control rather than the platform dropdown
- Web UI chapter strip — the splitter shows the pages as cards and puts the control in the gap between two of them: click a gap to start a chapter, the starting cards take an accent edge and a `Chapter NN` badge, and the ranges read out as you mark
- Web UI run stats — every page reports its size before and after, shown as step and page gauges, a total with the percentage, and a table of the last pages, so an encoder can be judged without leaving the run
- Web UI filmstrip — the preview shows the folder as thumbnails along the bottom; clicking one swaps the page in place, keeping the zoom
- Web UI page edits — a page can be moved, renamed or deleted from its card, instead of re-uploading the whole folder
- Web UI autosplit and EPUB extract — the chapter tool guesses boundaries from the page numbers, and the EPUB tool can unpack a book into a folder
- Web UI page identity — pages are addressed by a stable id in every link, uploads and local folders alike (stored as `<id>.<ext>` with a `_pages.json` name map, or a name-derived id where the folder is read-only), so a step that changes the extension (`jpegify`) or the name no longer breaks the preview's source switcher, its before/after pairing, or leaks a long file name into a URL — a run stages each volume as `<id>.<ext>` with its manifest and every op writes through the same rule, so a local page keeps one id from Input to Output
- Web UI tools — Release naming, the chapter splitter, the EPUB work and the PDF fix are a **Tools** area now instead of workspace pages, since they are one-and-done jobs over a folder; the EPUB tool renders a book into pages and diffs two EPUBs (replacing the exporter) and the PDF tool keeps the wide-page fix, each on its own page
- Web UI run history — the last thirty runs with their state, step count, target node and log, and a way to put an old run's graph back; the pages and snapshots are gone, and the page says so
- Web UI graph editing — undo and redo (buttons or `ctrl+z` / `ctrl+shift+z`), duplicating a node, and saving/loading the graph as JSON so a layout can be reused
- Web UI encoders — `Encode JPEG`/`Encode JPEG XL` are now JPEGify/JXLify, joined by AVIFify (libaom or maroontree), WEBPify (libwebp) and PNGify, so a run can deliver AVIF, WebP or PNG without leaving the graph
- Web UI preview page box — the frame follows the page on screen, so flipping to a portrait input inside a wide output no longer squeezes it into the output's aspect
- Web UI preview scroll lock — opening a page locks the page behind it and closing it restores the scroll position, so the full-screen viewer no longer scrolls the workspace underneath
- Web UI modules — the shell scripts are split into ES modules under `static/js/` (canvas, pages, input, preview), so one part can change without reading the whole file

## [0.35.0] (2026-12-18)

**New Features**
- `nmanga pgrt` (aliased as `nmanga umzi`) - Replace `umzi-native` with `pemulih-gambar-rt` (0.2.1+), adding CUDA, AMD HIP and Vulkan backends across Linux, Windows and macOS, native Rust `.ummodel` export in `to-ummodel`, and the `esrgan`, `dat2`, `span` and `fdat` `.ummodel` families
- `nmanga pgrt backends` - Inspect compiled/available `pemulih-gambar-rt` providers, `auto` fallback order and detected Vulkan/HIP devices
- `nmanga pgrt infer` and orchestrator `denoise`/`upscale` actions - Add `-be`/`--backend` (`auto`, `cuda`, `hip`, `vulkan`) and `--dll-dir` selection, automatically using FP32 input tensors for Vulkan and HIP where needed
- `nmanga lookup webp-quality`, `nmanga lookup avif-quality` and `nmanga lookup unsize` - Inspect WebP/AVIF quality parameters via `lukisan` 0.0.8 and estimate pre-downscale dimensions via `goresan` 0.0.4
- `nmanga rescale`, `nmanga rescale2` and orchestrator `rescale` - Add 7 new `gambaran` 0.0.3 resize kernels (`sinc`, `sincfast`, `jinc`, `parzen`, `cosine`, `lanczossharp`, `mks2021`)

**Changes**
- `nmanga lookup colorama --gpu` - Switch GPU acceleration from VapourSynth to `goresan`'s Vulkan device for `.mclrpack` models
- `nmanga lookup jpeg-quality` - Pass paths directly to `lukisan.estimate_jpeg_quality` so headers are read natively without buffering files into Python
- `nmanga posterize` and orchestrator `posterize` - Run SSIMULACRA2 verification directly with `lukisan.ssimulacra2` instead of VapourSynth
- **Breaking:** Remove VapourSynth support (`nmanga[vapoursynth]`, `autolevel3`, `posterize2`, `imops deblur2`, `lookup colorama -m vs-*`), and removed orchestrator fields (`mode`/`prefetch`/`threads` on `color_detect`/`move_color`, `v3`/`cache_mb`/`prefetch` on `leveling`, and `cache_mb`/`prefetch`/`vapoursynth` on `posterize`, which fail schema validation under `extra="forbid"`)

## [0.34.0] (2026-12-08)

**New Features**
- `nmanga orchestra process` - Run a reusable image action chain on a folder or recursively on nested folders, writing the results to a separate output tree
- `nmanga spreads detect` and the orchestration `spreads` action's `detect` - Find the two-page spreads of a volume from the pages themselves, reading either direction, and print the pairs `spreads join` takes
- Colour detection - `lookup colorama`, the orchestrator colour model and its actions accept an OGSOV or OGSOX `.mclrpack` through the new `model` field; the pack runs on goresan's native kernels, so neither torch nor ONNX Runtime is needed
- Orchestrator `jpegify` and `jxlify` actions - Convert every image of a volume to JPEG or JPEG XL, with `threads`, the usual skip actions, a dry-run summary, and `color_only` (default `false`) to restrict them to the detected color pages
- Orchestrator `color_jpegify` - Still converts only the color pages; it is now the `jpegify` action with `color_only` on by default
- `nmanga jxlify`, the `jxlify`/`color_jxlify` actions - Record the encoder settings each page was written with (`JXLDistance`, `JXLEffort`), so a `.jxl` release can be reproduced or audited long after the fact
- `nmanga tag` - Stamp the PNG `CreationTime`, `CreateDate` and `ModDate` chunks from the page's own timestamp, so a tagged PNG carries a date Windows and ExifTool readers can show

**Changes**
- Every image path now goes through the [serik.at image toolkit](https://github.com/noaione/gambaran-python): Pillow, wand, cykooz.resizer and jixelli are gone, together with their Python implementations of decoding, resizing, levelling, posterizing and deblurring
  - Decoding, conversion, resizing and colour management come from `gambaran`, and encoding and lossless optimization from `lukisan`
  - Auto levels, posterization and deblurring come from `goresan`, which also brings the new book-wide peak handling
  - Metadata reading and writing comes from `prasasti-gambar`, so exiftool is no longer needed; `tag` writes the Windows Explorer `XPTitle`/`XPAuthor`/`XPComment` tags again; a bare JPEG XL codestream is wrapped in a container to hold its tags, as exiftool did, and `strip --keep-colorspace` keeps the Exif colour space tags (ColorSpace, Gamma, InteropIndex) alongside the ICC profile
- `jxlify` output is now an ISO BMFF container rather than a bare JPEG XL codestream, because that is where the new provenance tags live; the pixels and the encode settings are unchanged, and it costs about 100 bytes a page
- ImageMagick is no longer needed either: `spreads join`, `forcegray` and the posterize actions are done in-process, which removes the `magick`, `--use-pil`, `--use-magick` and posterize `magick` paths
- **Breaking:** `--magick-exec`, `--exiftool-exec` and the `executables` configuration section are gone, since no external binary is used any more
- **Breaking:** `spreads join`/`split` and the `spreads` action no longer take `--use-pil` or `pillow`; the action's new `detect` field reuses that spot
- **Breaking:** `rescale`, `rescale2` and the `rescale` action now take gambaran's own kernel names — all 53 of them, such as `lanczos3`, `catmull-rom`, `bspline` and `ewa-ginseng` — instead of ImageMagick's filter names; a name we cannot run is rejected outright rather than approximated onto a nearby filter, and `--param-a`/`--param-b` (`param_a`/`param_b`) are gone with the ImageMagick kernels that took them
- **Breaking:** the posterize action's `mode` accepts `goresan` and `vapoursynth`; `pillow` is read as `goresan`, and `magick` is refused with a message
- `nmanga jpegify`, `nmanga jxlify` and the orchestrator `jpegify`/`color_jpegify`/`jxlify` actions - Encode in-process instead of spawning `cjpegli`/`cjxl` for every page; pages still decode one at a time, but the encode and the write run on a bounded thread pool, and `jxlify --distance 0.0` really is lossless instead of being rejected
- `nmanga jpegify` and the orchestrator `jpegify`/`color_jpegify` actions - Add `--progressive-search` (`progressive_search`) to search the progressive scan scripts and keep the smallest output
- `nmanga jpegify`, `nmanga jxlify` and the ML image writers - Resume the next page as soon as any worker finishes instead of waiting for the oldest page, so one slow page no longer idles the rest of the pool
- `nmanga jxlify` and the orchestrator `jxlify` action - Split the CPU count between the page workers and jixel's own encoder threads, so `-t 4` lets each page use the cores the other workers leave idle and a short folder still fills the machine
- `nmanga optimize`, the orchestrator `optimize` action and `nmanga releases --optimize` - Rewrite PNG with oxipng and JPEG with a coefficient transcoder, both off-thread, and report the bytes saved
  - `optimize` gains `-t`/`--threads`, `-l`/`--level` (oxipng preset 0-6) and `-r`/`--recursive` to optimize every nested comic folder; the action gains `threads` and `level`
  - `--aggressive`/`aggresive` now means "spend more effort": PNG gets the highest oxipng preset plus every lossless reduction, and a JPEG is re-encoded at quality 97 when that comes out smaller
- **Breaking:** `--pingo-exec` and the `pingo_path` configuration entry are gone, and `optimize` no longer rewrites WebP files, since pingo is no longer used
- **Breaking:** `--cjpegli-exec`/`--cjxl-exec` and the `cjpegli_path`/`cjxl_path` configuration entries are gone, since no external JPEG or JPEG XL encoder is needed anymore

**Fixes**
- `nmanga autoposterize` - Posterized pages are written as indexed PNG again, onto the exact shades the page measured and error diffused, so a four-level page stays a few hundred kilobytes instead of megabytes
- `nmanga rescale` and `nmanga rescale2` - `-fr`/`--factor` with a fractional factor (e.g. `0.5`) was rejected by the target validation, and now scales as asked
- Orchestrator `color_detect` - A volume that lists its colour pages no longer crashes while recording them
- `nmanga lookup colorama` - The default `--method` is `ogsov`, which the option actually accepts

## [0.33.0] (2026-11-28)

**New Features**
- `nmanga umzi infer` - Use umzi-native's GPU page tiler for fixed-tile inference, batching, overlap blending and stitching
- `nmanga umzi` - Support the `smosr` and `figsr` 2x kernel families across `peek`, `to-ummodel`, and `infer`:
  - Both join `gfisrv2` in supporting `--precision fp32` alongside `mixed` and `fp16`
  - `infer` pins each family's precision-scoped speedup switches (`fuse_silu`/`tune_convolutions` for `smosr`; `tune_convolutions`, `fp32_nchw`, `fuse_row_gate`, and `fuse_expand_gate` for `figsr`) while keeping lower-precision accumulation switches opt-in via `--kernel-option`
- `nmanga umzi` - Support the `mosr` 4x kernel family across `peek`, `to-ummodel`, and `infer`, with its `fp32` path and the `fused_gate`/`dw_fp16` switches `infer` pins for each precision
- `nmanga umzi infer` and `nmanga ort infer` - Add `-vt`/`--variable-tiling` to shrink edge tiles to the image remainder (or expand via `--tile-expand` to absorb small slivers and drop extra rows/columns) instead of padding every tile to `--tile-size`, with `--tile-bucket` snapping edge dimensions so similar pages share cached plans
- `nmanga umzi infer` - Pick how the native GPU tiler lays a page out with `-tm`/`--tiling` (`fixed`, `variable`, `even`, `fewest-even`), blend neighbours with `--overlap-method`, and let the runtime size each page's tiles from the free VRAM with `--fit-vram`; the defaults are now an `even` layout with batch `1` and `512`-pixel tiles instead of `64` and `128`
- Orchestrator `denoise` / `upscale` actions - Support Umzi `.ummodel` packages (`precision`, `kernel_options`, `use_plan_cache`, and `umzi_native` tool detection), PyTorch `.safetensors`/`.pth` checkpoints (`device_id` accepting `auto`/`cpu`/`cuda`/`cuda:N`, `preset`, `enable_compile`, `use_channels_last`), and variable tiling (`variable_tiling`, `tile_expand`, `tile_bucket`)

**Changes**
- The `denoiser` extras now require `umzi-native` 0.0.9, which brings the native GPU page tiler and the `smosr`, `figsr`, and `mosr` families
- Extracted shared tile-grid planning and directional feather-ramp calculation into `nmanga.ml.tiler` for both `onnx_backend` and `torch_backend`
- Reworked `nmanga.ml.onnx_backend` to keep its output canvas in `CHW` (quantizing non-overlapping outputs straight to `uint8` instead of allocating a full-page `float32` buffer) and moved PNG saving in `umzi infer`, `ort infer`, `torch infer`, and the orchestrator ML actions onto a bounded background writer (`AsyncImageWriter`) configurable via `-th`/`--threads` (`threads` on `denoise`/`upscale`) so disk encoding overlaps with GPU inference

## [0.32.0] (2026-11-23)

**New Features**
- `nmanga umzi` - Run `.ummodel` packages on the native Umzi CUDA runtime, without ONNX Runtime or TensorRT
  - `umzi infer` reads the package header first, then opens the session with the switches its family recommends (the GateRV3 fusions and projection timing, and the fused kernel of GateRV2, MoESR or GFISRv2), spelled out so an umzi upgrade cannot change them silently
    - The last tile batch is filled by repeating real tiles, so a page tail does not make the session prepare a second GPU shape
  - `umzi peek` reports what umzi's own CLI prints - schema, section table, geometry, weights and the family's schedule or block layout - plus every reason the installed runtime refuses a package
  - `umzi to-ummodel` packs a `.safetensors`, `.pth`, `.pt` or `.ckpt` checkpoint, and `--kernel` makes it fail unless the checkpoint detects as that family
  - `--precision mixed|fp16|fp32` - only GFISRv2 has the fp32 path, and another family is refused before a session opens
  - The tuned GPU plans are cached under `$DATA_DIR/umzi`, `--cache-dir` moves the folder and `--no-cache` turns the cache off
- `autolevel2`, `autolevel3` and the orchestrator `autolevel` action - Level pages without a usable black peak by the peak a strict majority of the book agree on, and pages peaking more than `--book-peak-tolerance` (6) above it by the same peak, since theirs is a dark tone rather than their black; `--no-book-peak-fallback` disables both
- `nmanga ort infer` - `--tta` averages each batch over 8 flips/rotations (about 8x slower); the orchestrator `denoise`/`upscale` actions expose it as `tta`
- `nmanga ort to-fp16` - Convert an ONNX model to fp16, running it once to validate the result
- Orchestrator `color_detect`/`move_color` - `mode: vapoursynth` classifies a whole volume with `mangacolor` in one pass rather than one ONNX/Pillow call per page, and `move_color` reuses the pages `color_detect` found

**Changes**
- **Breaking:** The old `nmanga autolevel` command is gone; use `autolevel2` or `autolevel3`
- `denoiser` installs `umzi-native` on Linux x86_64 and Windows AMD64, which the `nmanga umzi` commands need; it has no macOS or ARM Linux wheel yet
- Autolevel peak detection is cheaper and finds the page's black more reliably:
  - Counting shades in Pillow replaces the array pass
  - A 3x3 median runs first, so a JPEG's ringing at black no longer outvotes the real ink and leaves the page unlevelled
  - It searches up to gray(64) instead of gray(60), whose edge cut through dark tones and passed for a peak
- The `torch` backend caches compiled models under `$DATA_DIR/torch_inductor`, the same `$DATA_DIR` as `ort`
- `ort infer` and the orchestrator `denoise`/`upscale` actions tile with the waifu2x overlap-add: `tile_overlap` is now the real output overlap (stride `tile_size - tile_overlap`), so the same value runs fewer, cheaper tiles and seams blend
  - Overlapping runs replicate the page edge instead of padding it with `--background`, so outer tiles lose the black/white border (the flag still applies to non-overlapping runs)
- ONNX denoising keeps alpha, batches tiles to cut peak memory, and detects context-trimmed x1 outputs
- `lookup colorama` and the orchestrator `color_detect` action keep several pages in flight instead of classifying one at a time:
  - The Python OGSOV/OGSOX kernels run on a thread pool, so the decode, numpy work and model call overlap
  - The VapourSynth path requests frames async, keeping up to `--threads` pages in flight while the file moves run
- Every `--threads` default and orchestrator `threads` field is now `TOTAL_THREADS - 4` above eight threads, and half below that
- `autolevel3` and the orchestrator `autolevel` action's `v3` algorithm run the whole-book scan inside the plugin, so the decision no longer needs a Pillow pass before the graph:
  - `autolevel3` gains `--book-peak-tolerance` (default 6, `0..127`), which `autolevel2` already had
  - `--gpu` keeps working: the plugin scans the pages once when the stats node is built, and its decision is read off the stats frame
  - A page the policy excludes is copied, or re-encoded from the analysis clip under `--gray`, without the plugin evaluating a curve for it
  - The orchestrator `v3` algorithm now honours `book_peak_fallback` and `book_peak_tolerance`, which only `v2` read before
- `vapoursynth-nimages` 0.4.0 is required for the VapourSynth autolevel paths: the plugin medians the page before it counts shades and reports `NImagesBookPeakUsed`/`NImagesLevelEligible`, and `autolevel3` refuses a plugin without either
- The original OGSOX kernel uses less memory

**Fixes**
- ONNX inference feeds the precision the model declares and pads a short final batch to a static model's batch, so fp16 and fp32 files each get what they expect and TensorRT/TRT-RTX engines accept the last tiles
- Contrast stretching no longer divides by zero on a single-colour page
- Orchestrator color actions check their kernel's packages first (`torch`/`scipy` for OGSOV, ONNX Runtime for OGSOX), so a missing one aborts up front instead of on the first page
- A color pass that finds no color pages caches the empty result, so the move/jpegify actions do not scan the volume again

## [0.31.0] (2026-11-08)

**New Features**
- `nmanga ort infer` - One command replaces `nmanga upscale-trt` and `nmanga denoise-trt`, which only ever ran the same tiled inference. The scale factor decides the wording: x1 denoises, anything bigger upscales
  - `-be/--backend` names the execution provider in nmanga terms (`auto`, `trt-rtx`, `trt`, `cuda`, `amdgpu`, `migraphx`, `openvino`, `coreml`, `mlx`, `webgpu`). Naming one makes it mandatory, and `--strict-ep` now only applies to `auto`
  - `nmanga ort backends` prints what the installed runtime can use, with `--raw` adding the provider and device names. `-rtx/--with-nvrtx` becomes `--backend trt-rtx`
- `nmanga torch infer` - Run a checkpoint with PyTorch instead of ONNX Runtime
  - `--preset fast` applies the lean FDAT rewrites, `--preset original` runs the model untouched. FP32, batch 1, no autocast
  - Uses the validated torch tile grid, where the overlap is the total between two tiles, not the ONNX tiler
  - `--device auto|cpu|cuda:N`, optional `torch.compile` on CUDA, folder or `--recursive` input, PNG output
- `nmanga torch to-onnx` - Moved under the `torch` group, same options
- `nmanga lookup imagesize` - Lookup image sizes in an archive or folder
- The ONNX session builders, engine cache, tiling, ORT initialization and Windows ML discovery moved into `nmanga.ml`, with `nmanga.denoiser`, `nmanga.winml` and `nmanga.lazy` left as thin forwards

**Changes**
- `nmanga denoise`, `nmanga denoise-trt`, `nmanga upscale-trt` and `nmanga identify-quality` are gone, along with the `w2x_trt_path` setting. `prepare_model_runtime` is gone too, so the TensorRT builder is the only session path
- Orchestrator `denoise`/`upscale` actions - `precompiled` and `rtx_ep` become `backend`, and `data_type` defaults to `fp16`
- Orchestrator ML actions - Stop requiring `tensorrt`, `torch` and `onnx` as tools
- `safetensors` is an explicit `denoiser` dependency, `numpy` and `scipy` are regular ones, and the `autostuff` extra is gone
- `denoiser` installs `triton-windows` on Windows, which `torch.compile` needs there
- Split the machine learning extras by vendor. `denoiser` keeps the vendor neutral stack, and `denoiser-ort`, `denoiser-nvidia`, `denoiser-intel`, `denoiser-wgpu` or `denoiser-mlx` each add a runtime
  - `denoiser-nvidia` replaces the stock `onnxruntime`, so it conflicts with `denoiser-ort` and `denoiser-mlx`
  - No `denoiser-amd` yet, the `amdgpu` backend name is reserved

**Fixes**
- The GPU memory probe no longer raises when torch has no usable CUDA device, so the plugin extras fall back to the default workspace

## [0.30.0] (2026-11-07)

**New Features**
- `nmanga orchestra run-target` - Run the whole action chain on one target directory without listing it in `volumes`
  - The target has to live inside `base_path`, and actions that need volume metadata (`rename`, `spreads`) are refused up front
  - `--dry-run` prints what every action would do without touching a file
- `nmanga upscale-trt`, `nmanga denoise-trt` and the orchestrator ML actions - Add `-ws/--workspace-size`, `-cg/--cuda-graph` and `-sep/--strict-ep` so a comparison can reproduce the build settings
  - `nmanga denoise-trt` also grows `-rtx/--with-nvrtx` and `-qs/--quant-size`, which route it through the TensorRT RTX builder
- Orchestrator `denoise`/`upscale` actions - Add `workspace_size`, `enable_cuda_graph` and `strict_ep` fields

**Fixes**
- `nmanga upscale-trt` and `nmanga denoise-trt` - Build the TensorRT profiles from the dimensions the model declares, so a fixed `512x512` input no longer gets a contradictory default profile
- `nmanga upscale-trt`, `nmanga denoise-trt` and the orchestrator ML actions - Key the engine cache on the graph contents, precision, workspace, CUDA graph setting and TF32 policy instead of the pathname
- `nmanga upscale-trt`, `nmanga denoise-trt` and the orchestrator ML actions - Probe the scale factor with the batch size the engine was built for
- ONNX Runtime telemetry is disabled in the shared loader

## [0.29.0] (2026-10-29)

**New Features**
- Orchestrator `autolevel` and `posterize` actions - The `v3` and `vapoursynth` modes are now implemented, backed by the `nimages` plugin like `nmanga autolevel3` and `nmanga posterize2`, and carry the `cache_mb` and `prefetch` options
- `nmanga posterize2` - Metric guided posterization. `--bits` takes one depth or several, and several turn the command into a fan-out over the `vship` metrics
  - `--bits 2-5` or `--bits 2,3,4` posterize every candidate depth, score them per metric, and keep the least degraded depth every thresholded metric accepts
  - `--metrics` picks what scores the candidates (`ssimulacra2`, `butteraugli`, `cvvdp`), `--metric-min` sets a threshold per metric, and `--bits-policy` chooses between "fewest bits that passes" and the order given
  - A page no candidate passes is copied from the source, and every candidate hangs off one shared decode, so a volume costs one decode rather than one per page
  - One depth with no `--metrics` scores nothing, so `--bits 4` stays the fixed depth posterize it always was
  - **Breaking:** `--use-ssimulacra2` and `--ssim-min` are gone, their equivalent is `--bits <depth> --metrics ssimulacra2`
- `nmanga autolevel3`, `nmanga posterize2`, `nmanga deblur2` - The PNG encode and the publish now belong to `imgseqs.PNGWrite`, so the commands write the destination directly with no staging directory, and `--threads` is the number of open write requests
  - `nmanga deblur2` no longer fails on a 16-bit source, and the writer publishes truthful PNG metadata (`sBIT`, `cICP`)
- `nmanga autolevel3` - One output mode replaces `--keep-colorspace` and `--force-gray`
  - `--color/--gray`, colour by default: a page keeps its own container's colour, and `--gray` writes one plane per page
  - The analyzer reads the source pages directly, `--prefetch` (default 16) sizes the decoder lookahead, `--cache` bounds the frame cache, and `-v` reports timings, levels and peak flags
- `nmanga autolevel3` and `nmanga posterize2` - `--gpu` runs the analysis and leveling on the device. It needs `vapoursynth-nimages` 0.2.1 and a Vulkan 1.4 device, and stays off by default
- `nmanga posterize2` - Output comes from the chosen `Posterize` output instead of a float round trip, and a volume that resolves two pages to one destination is refused before the first write

**Changes**
- `nmanga autolevel3` - **Breaking:** `--keep-colorspace`, `--force-gray` and `-f/--format` are gone. Output is PNG only and the default flips from gray to colour

**Fixes**
- `nmanga shiftname` and the orchestrator `shift_rename` action - Work out a safe rename order automatically, and fail before touching anything when no safe order exists
  - A right shift is renamed descending and a left shift ascending, and `-r/--reverse` keeps meaning "number the pages bottom up"
  - A rename that fails partway is rolled back, an existing file is never replaced, and `-n/--dry-run` prints the order
- `nmanga shiftname` - Report a non-zero exit code when a rename cannot be performed
- `nmanga-gui` - Check the chapter ranges against the source images, forget the previous source when a new one fails to load, and spell out skipped pages instead of collapsing them into one label

## [0.28.0] (2026-09-27)

**New Features**
- `nmanga autolevel3` and `nmanga posterize2` - New VapourSynth based autolevel and posterize commands
- `nmanga-gui` - Optional PySide6 GUI for the manual split feature, install with the `gui` extra
  - Load a folder of images or an archive and see the pages as a thumbnail grid
  - Drag a folder or archive from the file manager and drop it anywhere on the window to load it
  - Drag-select pages into chapter ranges, type the ranges directly, or press Add to append the next range
  - Skip pages with a comma separated list such as `1,5-20`, which is kept visible in the range and in the
    uncovered page warnings
  - Preview which chapter owns each page, and get warned about uncovered, overlapping, or missing pages,
    with the page numbers listed
  - Carry a volume per chapter, so an omnibus can be split into `v01-02` chapters
- `nmanga posterize` and `nmanga autolevel2` - Add faster color detection and a VapourSynth decode path

**Fixes**
- `nmanga upscale-trt` and `nmanga denoise-trt` - Clamp the batch size down to the one hardcoded in the model
  (e.g. an input shape of `[1, 3, height, width]`) instead of failing with an `INVALID_ARGUMENT` error
- `nmanga upscale-trt` and `nmanga denoise-trt` - Report a proper error when the model declares a fixed tile size
  that differs from the requested one

## [0.27.1] (2026-09-12)

**Changes**
- `nmanga spreads join` - Add `--gap`
- `--recursive` now skips folders that hold no images, and the posterize commands gained the option
- `nmanga epub` - Add EPUB diffing

**Fixes**
- Orchestrator ML actions - Fix `rtx_ep` not being applied
- `spreads split` - Fix the split output and the model cache directory

## [0.27.0] (2026-07-28)

**New Features**
- `nmanga jxlify` - Convert images to JPEG XL with `cjxl`, plus a `cjxl_path` configuration entry

## [0.26.0] (2026-07-22)

**New Features**
- `nmanga upscale-trt`, `nmanga denoise-trt` and the orchestrator ML actions - Add `-to/--tile-overlap`
- Orchestrator - Omnibus volume numbering
- `nmanga epub render` - Render EPUB pages to images with Playwright, install with the `epub-render` extra
- Faster color detection, and `--fast` for the color lookup

**Fixes**
- Fix the TRT-RTX GPU capability check to query the requested device instead of the current one

## [0.25.0] (2026-06-28)

**New Features**
- `nmanga imops` - Image operations command
- `nmanga rescale` - Add `-f/--force`
- Orchestrator `posterize` action - SSIMULACRA2 check

**Changes**
- The default thread count is now half of the CPU threads

## [0.24.0] (2026-06-07)

**New Features**
- `nmanga install-completion` - Install shell completion for the current shell
- New ML actions for the orchestrator
- MiGraphX and OpenVINO can be enabled through WinML
- `nmanga lookup` - Color page moving
- Improved autolevel

**Changes**
- Python 3.12 is the new minimum

## [0.23.0] (2026-03-11)

**New Features**
- `nmanga orchestra` - Create/run a JSON file that will run multiple functions in nmanga together
- `nmanga upscale-trt` - Upscale images with an ONNX model
- `nmanga rescale` - Rescale images with a chosen kernel
- `nmanga releases` and `nmanga releasesch` - Auto quality detection, backed by the configured LQ/HQ thresholds
- `nmanga epub-extract` - Extract images from an EPUB
- Add tools to check for broken images
- Add a quick grayscale image lookup/mover
- Reworked CLI display with `rich-click` for better experience
- Implemented threaded tagging for better performance
- Use `rich` progress bar for better progress display
- Implement better support for outputing to STDOUT/STDERR in threaded functions
- Add `--recursive` option to the following commands:
  - `nmanga denoise-trt`
  - `nmanga autolevel2`
  - `nmanga jpegify`
- `nmanga manualsplit` now accepts a folder of images, not just an archive
- `nmanga manualsplit` supports a volume per chapter range (including omnibus ranges such as `1-2`)
  - Use `-vol 1-2` for a whole-omnibus default, or `--per-chapter-volume` to set one per chapter
- `nmanga manualsplit` accepts a comma separated list of pages (for example `1,5-20`) to skip pages inside a
  chapter range; a comma turns off the bare number "until the end" form so the last page must be given

**Changes**
- Improve manual split filename matcher
- Move denoise and spreads joiner to the main nmanga module instead of in CLI part only
- Adjust image gray level peak detection
- Allow modifying compression level when packing archives
  - Use `-cl/--compression-level` option in `nmanga pack` and `nmanga packepub`
  - Alternatively, use `compress_level` in the `pack` orchestrator action
- Move from standard `click` to `rich-click` for better CLI experience
- Make threaded worker run function serially when threads is set to 1 to avoid overhead

## [0.22.0] (2025-10-20)

**Changes**
- Moved to the `uv` ecosystem, with a `uv.lock` and CI installing through `uv`
- More typing fixes, and ruff runs over the whole package

**Fixes**
- Fix some issues with PDF images extraction and compositing

## [0.21.0] (2025-10-13)
**New Features**
- Add `posterize` and `autoposterize` command to reduce the number of shades in the image
  - Posterize: Reduce to fixed number of shades (2, 4, 8, 16, 32, 64, 128)
  - Autoposterize: Reduce to optimal number of shades based on threshold percentage (default 0.5%)
- Add `--use-pil` to `nmanga spreads join` command to use Pillow instead of ImageMagick for joining spreads

**Changes**
- Make `magick convert` to be `magick` instead since it's deprecated in ImageMagick 7+
- Properly say how many images is copied without autolevel
- Force use UTF-8 when opening archive metadata
- Add `--keep-colorspace` on `autolevel2` command to keep original colorspace
- Add more detailed info on `denoise-trt` command
- Fix issue with `nmanga merge` command not working properly

**Refactor**
- Move to Python 3.10+ as minimum and change typing to use built-in generics

## [0.20.0] (2025-08-29)
**New Features**
- PDF handling via `nmanga pdf`
  - Added `pymupdf` (fitz) dependency for PDF handling
  - Add `nmanga pdf extract` command to extract images from PDFs
  - Add `nmanga pdf identify` command to show PDF DPI and page size information
  - Add `nmanga pdf export` command to export PDF pages as images
- (Experimental) automatic color leveling with Pillow via `nmanga autolevel2`
  - There might be miniscule difference with ImageMagick version, so YMMV

**Fixes**
- Make manga title optional in `nmanga shiftname` command
- Add missing proper command handler in `nmanga denoise-trt` command

**Refactor**
- Remove `nmanga detect-grayscale` command as it's not really useful
- Raise the minimum Pillow image size
- Bump all dependencies

## [0.19.0] (2025-08-27)
**New Features**
- Add `nmanga denoise-trt` command to denoise images via TensorRT/ONNX Runtime (Experimental)
  - Needs `onnxruntime`, `onnxruntime-gpu`, `tensorrt` and all the NVIDIA related dependencies installed

**Fixes**
- Fix missing `p` prefix on page numbering when using `nmanga shiftname`
- Fix broken recommendation

**Refactor**
- Use proper single thread when threads is set to 1

## [0.18.0] (2025-08-27)
**New Features**
- Add `nmanga denoise` command to denoise images via ImageMagick
  - Also include `nmanga identify-quality` to identify image quality via ImageMagick
- Add `nmanga detect-grayscale` to detect grayscale images via HSV color space calculation
  - Needs `scikit-image`, `numpy`, and `Pillow` installed
- Add `nmanga shiftname` to bulk rename files with padded number
  - Useful for renaming files like `img_1.jpg`, `img_2.jpg`, ... to `p000.jpg`, `p001.jpg`, ...
  - Supports adding manga title and volume to the name.

**Fixes**
- Fix `--format` option in `nmanga autolevel` command

## [0.17.0] (2025-08-27)
**New Features**
- Add `nmanga autolevel` command to auto-level images via ImageMagick

## [0.16.5] (2025-08-22)
**Fixes**
- Support 4-digits for page number, 4 digits for chapter, and 3 digits for volume
- Fix weird volume number being used

## [0.16.4] (2025-05-27)
**Refactor**
- Better handling of oneshot in `nmanga releases` command

**Build**
- Bump all dependencies

## [0.16.3] (2024-06-20)
**Fixes**
- Manual split on page number mode not working as intended.

## [0.16.2] (2024-06-10)
**Fixes**
- Use `.webp` extension on spreads join properly

## [0.16.1] (2024-05-30)
**Fixes**
- Regex escape publication type like `raw-d` and more

## [0.16.0] (2024-04-18)
**New Features**
- **[BREAKING CHANGES]** Remove `--png-tag` option, use `exiftool` instead to tag PNG images

**Changes**
- Apply `--extra-meta` or `extra_archive_metadata` to manga title
  - Before: `Test Title - cXXX (vXX) - pXXX [CH Extra] [dig] [Publisher] [Ripper]`
  - After: `Test Title [VOL Meta] - cXXX (vXX) - pXXX [CH Meta] [dig] [Publisher] [Ripper]`

## [0.15.0] (2024-04-11)
**New Features**
- Add new option `-ex/--extra-meta` to add extra text before publication type on the archive filename
  - Use case: `Test Manga v01 (20xx) (Omnibus 2-in-1) (Digital) (nao)`
  - Command used: `nmanga pack -t "Test Manga" -ex "Omnibus 2-in-1" -vol 1 -br round -c nao`
- Added `digital-raw` publication type which will use `raw-d` in image filename and `Digital` in archive filename

**Changes**
- [BREAKING CHANGES] Make `format_archive_filename` and `format_daiz_like_filename` parameters to be all positional.

## [0.14.1] (2024-03-21)
**Changes**
- Fix `filename` attribute missing
- Refactor a bit more on `pathlib.Path` usages

## [0.14.0] (2024-03-21)
**Changes**
- Bump all dependencies
  - Also fix problem with unrar2 failed to install
- Lint code with ruff

## [0.13.0] (2024-01-11)
**New Features**
- Modify file timestamp with `nmanga timewizard`

## [0.12.0] (2023-10-30)
**New Support/BREAKING CHANGES**
- Use `unrar2-cffi` for modern Python
- Drop Python <3.9

## [0.11.3] (2023-09-18)
**Fixes**
- Do not remove transparency on PNG

## [0.11.2] (2023-08-09)
**Fixes**
- exiftool not detected properly
- Fix wrong exception catch for catching command timeout
- Do an image count check when checking for all image filename validity on `releases` and `releasesch`

## [0.11.1] (2023-08-08)
**Fixes**
- Re-add missing parameters for old alpha version of `pingo`

## [0.11.0] (2023-08-08)
**New Features**
- Support pingo 1.x
  - Default main command are: `pingo -notrans -notime -lossless -s4`
    - With aggresive mode:
      - JPEG: Remove `-lossless` and add `-q=97`
      - WEBP: Remove `-lossless` and add `-webp`
- Enable PNG tagging via command option

## [0.10.3] (2023-06-29)
**Fixes**
- Properly support special volume scanning/collection

## [0.10.2] (2023-06-29)
**New Features**
- Inject metadata to PNG via bytes injection
  - To enable, use `nmanga config` and configure the experimental part
- Raw tagging with provided metadata instead of custom metadata formatting we use
- Add support for special numbered volume (v01.5) etc.

## [0.10.1] (2023-06-15)
**Fixes**
- Tagging for chapter release is incorrect

## [0.10.0] (2023-06-14)
**Refactor**
- Move `nmanga.cli.constants` to `nmanga.constants` and move the original into `nmanga._metadata`

**New Features**
- Allow the "unsecure" characters back on Linux

## [0.9.1] (2023-05-26)
**Refactor**
- Restructure the module structure
- Add initial tests file

**Fixes**
- More filename format fix
- Wrong typing

## [0.9.0] (2023-05-17)
**BREAKING CHANGES**
- Deprecated `--is-high-quality` in favor of `--quality` for marking LQ/HQ image

**Fixes**
- Publication type not being written
- Extra mapping is now gated behind empty check before processing
- Fix typo when it should use `manga_volume_text` instead of `manga_volume

## [0.8.2] (2023-05-17)
**New Features**
- Add configurable option for default publication type

**Refactor**
- Create a function for creating filename format, simplify it too.
- This changes the formatting around a bit.

## [0.8.1] (2023-05-17)
**New Features**
- Add `nmanga releasesch` to rename a single chapter.
  - Same with spreads, it needs a minimum of `p000` for filename.

## [0.8.0] (2023-05-15)
**New Features**
- Add support for archiving to `epub` (ZIP archive) or `cb7` (7z archive)
- Add support for other publication type in the filename
  - magazine
  - web
  - scan/c2c

**Fixes**
- Move all `pack` command to it's own module (`nmanga.cli.archive`)

## [0.7.2] (2023-05-09)
**New Features**
- Add `chapter_add_c_prefix` default behaviour configuration (add `c` prefix to chapter packing `c001` instead of just `001`)
- Add `chapter_special_tag` default behaviour configuration (use `#` instead of `x` as special chapter number separator)

**Fixes**
- Fix typo in config warning decorator

## [0.7.1] (2023-05-09)
**New Features**
- Add `nmanga packcomment` to modify archive comment

## [0.7.0] (2023-05-01)
**New Features**
- Add `nmanga configure` to configure some defaults behaviour and executable path
- Allow `--revision` parameter in image tagging

## [0.6.0] (2023-04-07)
**BREAKING CHANGES**
- Move `spreads` command to `spreads join` to join spreads

**New Features**
- Add new feature called `spreads split` to split joined spreads

## [0.5.0] (2023-03-25)
**BREAKING CHANGES**
- Remove `nmanga level` command, just use `magick mogrify` instead.

## [0.4.4] (2023-02-21)
**Fixes**
- Support for web/mag/c2c/paper/scan in `autosplit` checking

## [0.4.3] (2023-02-21)
**New Features**
- Better optimizer command output
- Allow for oneshot volume in `releases` command
- Allow for adding revision number to `pack`/`releases`

**Fixes**
- Simplify or unify some options for less repeat.

## [0.4.2] (2023-01-27)
**Fixes**
- Fix broken spreads join command

## [0.4.1] (2023-01-27)
**Fixes**
- Do not use recursive glob when packing
- Support for text behind `p001` that should be added back

## [0.4.0] (2023-01-18)
**New Features**
- Add `nmanga packepub` command for novel packing
- Allow a really basic page numbering for `spreads join` (Basically needs minimum of `p000` or `p001-002`)

**Fixes**
- Print the final text when stopping console status

## [0.3.4] (2023-01-18)
**Fixes**
- Expect only float or int for `--volume` and `--chapter`

## [0.3.3] (2023-01-17)
**New Features**
- Add `--chapter` option for `nmanga pack` that allow for single chapter packing naming.

## [0.3.2] (2023-01-17)
**Fixes**
- Extend the image mimetype checking for modern image formats.

## [0.3.1] (2022-12-27)
**Fixes?**
- Only allow `.jpg` files for optimizing/tagging

## [0.3.0] (2022-12-26)
**New Features**
- Add support for optimizing images via `pingo`
- Include the command `nmanga optimize` too.

## [0.2.4] (2022-12-26)

**Fixes**
- Properly handle single chapter float number

## [0.2.3] (2022-12-25)

**New Features**
- Add floating chapter (extra/omake/bonus) number into the image filename if needed. (Mainly for numbering below `.5`)

**Fixes**
- Force `--volume` as required in `nmanga tag`

## [0.2.2] (2022-12-21)

**New Features**
- Add separate `nmanga tag` command.

**Fixes**
- Fix utf-8 handling for zipfile that does not use it properly via [`ftfy`](https://pypi.org/project/ftfy/)

## [0.2.1] (2022-12-07)

**Build**
- Bump requirements

## [0.2.0] (2022-08-30)

**New Features**
- All-in-One class for archive opener and new command ([#2](https://github.com/noaione/nao-manga-rls/pull/2))

## [0.1.1] (2022-08-03)

**Fixes**
- Fix `.rar` file unable to be opened.

## [0.1.0] (2022-07-06)

Rewritten every thing as a module with `nmanga` namespace.
