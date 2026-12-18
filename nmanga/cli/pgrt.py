"""
MIT License

Copyright (c) 2022-present noaione

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

# pemulih-gambar-rt commands: inspect `.ummodel` packages, probe GPU backends, and run inference.

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Literal, cast

import rich_click as click
from rich.table import Table

from .. import file_handler, term
from ..common import AsyncImageWriter
from ..encoder import load_image
from ..ml.onnx_backend import denoise_single_image_with_overlap
from ..ml.onnx_cache import get_data_dir
from ..ml.pgrt import (
    PGRT_BACKENDS,
    PGRT_CHECKPOINT_SUFFIXES,
    PGRT_FAMILIES,
    PGRT_OVERLAP_METHODS,
    PGRT_PRECISIONS,
    PGRT_TILINGS,
    PgrtBackend,
    PgrtOverlapMethod,
    PgrtPackageInfo,
    PgrtSession,
    PgrtSessionPool,
    PgrtTiling,
    create_pgrt_session,
    describe_package,
    export_ummodel,
    fit_native_tile_size,
    get_pgrt,
    parse_kernel_options,
    pgrt_tiling_constraints,
    preload_pgrt_libraries,
    read_ummodel,
    resolve_precision,
    run_pgrt_tiled_image,
    session_uses_fp32_inputs,
)
from ..ml.tiler import TilingPolicy
from . import options
from ._deco import check_config_first, time_program
from .base import NMangaCommandHandler

console = term.get_console()

__all__ = ("pgrt_group",)

_BACKEND_ORDER: tuple[tuple[str, str], ...] = (
    ("cuda", "CUDA"),
    ("hip", "AMD HIP"),
    ("vulkan", "Vulkan"),
)

_VULKAN_DEVICE_TYPES: dict[int, str] = {
    0: "other",
    1: "integrated",
    2: "discrete",
    3: "virtual",
    4: "cpu",
}


def _format_vulkan_api_version(version: object) -> str | None:
    if not isinstance(version, int) or version <= 0:
        return None
    return f"Vulkan {version >> 22}.{(version >> 12) & 0x3FF}.{version & 0xFFF}"


def _format_vulkan_device(dev: dict[str, object]) -> str:
    dev_type_raw = dev.get("device_type")
    if isinstance(dev_type_raw, int):
        dev_type = _VULKAN_DEVICE_TYPES.get(dev_type_raw, str(dev_type_raw))
    else:
        dev_type = str(dev_type_raw or "unknown")
    driver = " ".join(str(dev[k]) for k in ("driver_name", "driver_info") if dev.get(k))
    api_ver = _format_vulkan_api_version(dev.get("api_version"))
    coop = "coopmat" if dev.get("cooperative_matrix") else "portable"
    fp16 = "fp16" if dev.get("shader_float16") and dev.get("storage_buffer16") else "no-fp16"
    subgroup = f"subgroup {dev['subgroup_size']}" if dev.get("subgroup_size") else None
    header = f"[{dev.get('index', '?')}] {dev.get('device_name', 'unknown')}"
    if driver:
        header += f" ({driver})"
    details = ", ".join(part for part in (dev_type, api_ver, coop, fp16, subgroup) if part)
    return f"{header} — {details}"


def _format_bytes(num_bytes: int) -> str:
    for unit, scale in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if num_bytes >= scale:
            return f"{num_bytes / scale:.2f} {unit}"
    return f"{num_bytes} B"


@click.group(
    name="pgrt",
    help="(Experimental) Run native `.ummodel` packages via pemulih-gambar-rt (CUDA, HIP, Vulkan)",
)
def pgrt_group():
    """Native model commands, backed by the `pemulih-gambar-rt` runtime."""
    pass


def _print_package(info: PgrtPackageInfo) -> None:
    """Print the report lines of one package, problems as warnings."""
    print_line = console.info if info.supported else console.warning
    for line in describe_package(info):
        print_line(line)


@pgrt_group.command(
    name="backends",
    help="Show which GPU backends pemulih-gambar-rt can actually run on this machine.",
    cls=NMangaCommandHandler,
)
@click.option(
    "--dll-dir",
    "dll_dirs",
    multiple=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Extra directories to search for GPU runtime or Vulkan loader libraries, repeatable",
)
@click.option(
    "--raw",
    "show_raw",
    is_flag=True,
    default=False,
    help="Also show library preload status and device details",
)
def list_backends(dll_dirs: tuple[Path, ...], show_raw: bool):
    """Show which GPU backends pemulih-gambar-rt can actually run on this machine."""
    try:
        pgrt = get_pgrt()
    except ImportError as exc:
        raise click.ClickException(str(exc)) from exc

    console.info(f"pemulih-gambar-rt {pgrt.__version__}")
    preload_results = preload_pgrt_libraries(dll_dirs)
    compiled = set(pgrt.get_providers())
    available = list(pgrt.available_providers())
    available_set = set(available)

    table = Table(box=None, pad_edge=False, show_header=True)
    table.add_column("backend", style="bold cyan", no_wrap=True)
    table.add_column("compiled", no_wrap=True)
    table.add_column("status", no_wrap=True)
    table.add_column("label", style="dim")
    for key, label in _BACKEND_ORDER:
        is_compiled = key in compiled
        is_available = key in available_set
        if not is_compiled:
            status_text = "[dim]-[/dim]"
        elif is_available:
            status_text = "[green]available[/green]"
        else:
            status_text = "[yellow]not available[/yellow]"
        table.add_row(
            key,
            "[green]yes[/green]" if is_compiled else "[dim]no[/dim]",
            status_text,
            label,
        )
    console.console.print(table)

    if available:
        first_label = dict(_BACKEND_ORDER).get(available[0], available[0])
        console.info(f"`auto` would try: {', '.join(available)} (first: {available[0]} / {first_label})")
    else:
        console.warning("`auto` has no usable backend on this machine.")

    vulkan_devs: list[dict[str, object]] = []
    if "vulkan" in available_set or (show_raw and "vulkan" in compiled):
        try:
            vulkan_devs = pgrt.vulkan_devices()
        except RuntimeError as exc:
            console.warning(f"Vulkan device probe failed: {exc}")
    if vulkan_devs:
        console.info("Vulkan devices:")
        for dev in vulkan_devs:
            console.info(f"  {_format_vulkan_device(dev)}")

    hip_devs: list[dict[str, object]] = []
    if "hip" in available_set or (show_raw and "hip" in compiled):
        try:
            hip_devs = pgrt.hip_devices()
        except RuntimeError as exc:
            console.warning(f"HIP device probe failed: {exc}")
    if hip_devs:
        console.info("HIP devices:")
        for dev in hip_devs:
            total = dev.get("total_memory_bytes")
            vram = f", {_format_bytes(total)} VRAM" if isinstance(total, int) and total > 0 else ""
            console.info(f"  [{dev.get('index', '?')}] {dev.get('device_name', 'unknown')}{vram}")

    if show_raw and preload_results:
        console.info("Preloaded libraries:")
        for lib_name, error in preload_results.items():
            state = "ok" if error is None else error
            console.info(f"  {lib_name}: {state}")

    return 0


@pgrt_group.command(
    name="peek",
    help="Read what a `.ummodel` package declares, without initializing any GPU runtime.",
    cls=NMangaCommandHandler,
)
@click.argument(
    "models",
    nargs=-1,
    required=True,
    metavar="MODEL...",
    type=click.Path(exists=True, path_type=Path),
)
def peek(models: tuple[Path, ...]):
    """Read what a `.ummodel` package declares."""

    candidates: list[Path] = []
    for model in models:
        if model.is_dir():
            candidates.extend(sorted(model.glob("*.ummodel")))
        else:
            candidates.append(model)
    if not candidates:
        raise click.ClickException("No .ummodel packages found in the given paths.")

    failed = False
    for model in candidates:
        try:
            info = read_ummodel(model)
        except ImportError as exc:
            raise click.ClickException(str(exc)) from exc
        except (OSError, ValueError) as exc:
            console.error(f"{model}: {exc}")
            failed = True
            continue

        _print_package(info)
        failed = failed or not info.supported

    return 1 if failed else 0


@pgrt_group.command(
    name="to-ummodel",
    help="Pack safetensors or PyTorch checkpoints into `.ummodel` packages.",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=False, disable_folder=False)
@click.option(
    "-k",
    "--kernel",
    "kernel",
    type=click.Choice(list(PGRT_FAMILIES)),
    default=None,
    help="Fail unless the checkpoint detects as this kernel family",
)
@click.option(
    "-o",
    "--output",
    "output_dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Where to write the packages, defaults to each checkpoint's own folder",
)
@time_program
def to_ummodel(path_or_archive: Path, kernel: str | None, output_dir: Path | None):
    """Pack safetensors or PyTorch checkpoints into `.ummodel` packages."""

    accepted = ", ".join(PGRT_CHECKPOINT_SUFFIXES)
    candidates: list[Path] = []
    if path_or_archive.is_file():
        if path_or_archive.suffix.lower() not in PGRT_CHECKPOINT_SUFFIXES:
            raise click.BadParameter(
                f"{path_or_archive.name} is not one of: {accepted}",
                param_hint="path_or_archive",
            )
        candidates.append(path_or_archive)
    else:
        candidates.extend(
            sorted(
                file
                for file in path_or_archive.iterdir()
                if file.is_file() and file.suffix.lower() in PGRT_CHECKPOINT_SUFFIXES
            )
        )

    if not candidates:
        raise click.ClickException(f"No {accepted} checkpoints found in {path_or_archive}.")

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    failed = False
    for checkpoint in candidates:
        destination = (output_dir or checkpoint.parent) / f"{checkpoint.stem}.ummodel"
        if destination.exists():
            console.info(f"{destination.name} already exists, skipping.")
            continue

        console.info(f"Packing {checkpoint.name} into {destination.name}...")
        try:
            info = export_ummodel(checkpoint, destination, kernel=kernel)
        except ImportError as exc:
            raise click.ClickException(str(exc)) from exc
        except (OSError, RuntimeError, ValueError) as exc:
            console.error(f"{checkpoint.name}: {exc}")
            failed = True
            continue

        _print_package(info)

    return 1 if failed else 0


@pgrt_group.command(
    name="infer",
    help="Denoise or upscale images by running a `.ummodel` package over them.",
    cls=NMangaCommandHandler,
)
@options.path_or_archive(disable_archive=True)
@options.dest_output()
@click.option(
    "-m",
    "--model",
    "model_path",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    required=True,
    help="The `.ummodel` package to run, a x1 model denoises and a x2/x4 model upscales",
)
@click.option(
    "-be",
    "--backend",
    "backend",
    type=click.Choice(list(PGRT_BACKENDS), case_sensitive=False),
    default="auto",
    show_default=True,
    help="The GPU backend to run on (`auto` tries CUDA, AMD HIP, then Vulkan)",
)
@click.option(
    "-d",
    "--device",
    "device_id",
    type=options.ZERO_POSITIVE_INT,
    default=0,
    show_default=True,
    help="The GPU device index in the selected backend",
)
@click.option(
    "-b",
    "--batch-size",
    "batch_size",
    type=options.POSITIVE_INT,
    default=1,
    show_default=True,
    help="How many tiles to run per inference call, higher values use more VRAM",
)
@click.option(
    "-t",
    "--tile-size",
    "tile_size",
    type=options.POSITIVE_INT,
    default=512,
    show_default=True,
    help="The largest tile edge to feed the model, the runtime keeps it aligned to the model and fits larger pages",
)
@click.option(
    "-to",
    "--tile-overlap",
    "tile_overlap",
    type=options.ZERO_POSITIVE_INT,
    default=0,
    show_default=True,
    help="Total overlap between two neighbouring tiles (stride is tile-size minus this)",
)
@click.option(
    "-cs",
    "--contrast-stretch",
    "contrast_stretch",
    is_flag=True,
    default=False,
    show_default=True,
    help="Apply contrast stretching in pre-processing, in some cases this could made it worse",
)
@click.option(
    "--tta",
    "tta",
    is_flag=True,
    default=False,
    show_default=True,
    help="Average each batch over its 8 flips/rotations (test-time augmentation), about 8x slower",
)
@click.option(
    "-bg",
    "--background",
    "background",
    type=click.Choice(["black", "white"], case_sensitive=True),
    default="black",
    show_default=True,
    help="The background color to use for padding non-overlapping runs",
)
@click.option(
    "-p",
    "--precision",
    "precision",
    type=click.Choice(list(PGRT_PRECISIONS), case_sensitive=False),
    default="fp16",
    show_default=True,
    help="The precision the session runs at (GateRV2 and MoESR on CUDA only support mixed/fp16)",
)
@click.option(
    "-cd",
    "--cache-dir",
    "cache_dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Where to keep tuned GPU plans and Vulkan shader pipelines, defaults to nmanga's data directory",
)
@click.option(
    "--no-cache",
    "no_cache",
    is_flag=True,
    default=False,
    show_default=True,
    help="Do not save or reuse cached GPU plans/pipelines, every run builds them again",
)
@click.option(
    "-cg",
    "--cuda-graph/--no-cuda-graph",
    "enable_cuda_graph",
    default=True,
    show_default=True,
    help="Capture the forward pass into a CUDA graph (CUDA backend only)",
)
@click.option(
    "-ko",
    "--kernel-option",
    "kernel_options",
    multiple=True,
    metavar="NAME=VALUE",
    help="Backend/family kernel switch that overrides the recommended one, repeatable",
)
@click.option(
    "--dll-dir",
    "dll_dirs",
    multiple=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Extra directories to search for GPU runtime or Vulkan loader libraries, repeatable",
)
@click.option(
    "-tm",
    "--tiling",
    "tiling",
    type=click.Choice(list(PGRT_TILINGS), case_sensitive=False),
    default="even",
    show_default=True,
    help=(
        "The page layout: `fixed` pads every tile, `variable` shrinks or expands the edges, "
        "`even` and `fewest-even` round every tile to a similar shape"
    ),
)
@click.option(
    "--overlap-method",
    "overlap_method",
    type=click.Choice(list(PGRT_OVERLAP_METHODS), case_sensitive=False),
    default="centered",
    show_default=True,
    help="How neighbouring tiles blend, `centered` caps the blend at half the tile's body",
)
@click.option(
    "--fit-vram",
    "fit_vram",
    is_flag=True,
    default=False,
    show_default=True,
    help="Let the runtime pick the largest tile size each page fits in the free VRAM",
)
@options.threads_alt
@options.recursive
@check_config_first
@time_program
def infer(
    path_or_archive: Path,
    dest_output: Path,
    model_path: Path,
    backend: PgrtBackend,
    device_id: int,
    batch_size: int,
    tile_size: int,
    tile_overlap: int,
    contrast_stretch: bool,
    tta: bool,
    background: Literal["black", "white"],
    precision: str,
    cache_dir: Path | None,
    no_cache: bool,
    enable_cuda_graph: bool,
    kernel_options: tuple[str, ...],
    dll_dirs: tuple[Path, ...],
    tiling: PgrtTiling,
    overlap_method: PgrtOverlapMethod,
    fit_vram: bool,
    threads: int,
    recursive: bool,
):
    """Denoise or upscale images by running a `.ummodel` package over them."""

    if not path_or_archive.is_dir():
        raise click.BadParameter(
            f"{path_or_archive} is not a directory. Please provide a directory.",
            param_hint="path_or_archive",
        )

    if model_path.suffix.lower() != ".ummodel":
        raise click.BadParameter(
            f"{model_path.name} is not a `.ummodel` package. Pack it first with `nmanga pgrt to-ummodel`.",
            param_hint="model_path",
        )

    if tile_overlap * 2 >= tile_size:
        raise click.BadParameter(
            "Tile overlap must be less than half the tile size.",
            param_hint="tile_overlap",
        )

    if tta and tiling not in ("fixed", "variable"):
        raise click.BadParameter(
            "`--tta` runs the shared CPU tiler, which only lays out `fixed` and `variable` pages.",
            param_hint="tiling",
        )

    if fit_vram and tta:
        raise click.BadParameter(
            "`--fit-vram` sizes the native GPU tiler, which a `--tta` run does not use.",
            param_hint="fit_vram",
        )

    selected_backend = cast("PgrtBackend", backend.lower())
    try:
        overrides = parse_kernel_options(kernel_options)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="kernel_option") from exc

    try:
        package = read_ummodel(model_path)
    except ImportError as exc:
        raise click.ClickException(str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise click.ClickException(f"Could not read {model_path.name}: {exc}") from exc

    if not package.supported:
        problems = "\n".join(f"- {problem}" for problem in package.problems)
        raise click.ClickException(f"{model_path.name} cannot run on this pemulih-gambar-rt build:\n{problems}")

    try:
        selected_precision = resolve_precision(package.family, precision, backend=selected_backend)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="precision") from exc

    candidates: list[Path] = []
    if not recursive:
        candidates.append(path_or_archive)
    else:
        console.info(f"Recursively collecting folder in {path_or_archive}...")
        for comic in file_handler.collect_all_comics(path_or_archive, dir_only=True):
            candidates.append(comic)
        console.info(f"Found {len(candidates)} folders to process.")

    if not candidates and recursive:
        console.warning("No valid folders found to process.")
        return 1

    resolved_cache: Path | None = None
    if not no_cache:
        resolved_cache = cache_dir if cache_dir is not None else get_data_dir() / "pgrt"
        resolved_cache.mkdir(parents=True, exist_ok=True)

    # TTA averages 8 flips per tile on the CPU tiler, which cannot lay out `even` pages.
    tiling_policy = TilingPolicy(mode="fixed")
    if tta and tiling == "variable":
        alignment, min_tile = pgrt_tiling_constraints(package)
        tiling_policy = TilingPolicy(mode="variable", alignment=alignment, min_tile_size=min_tile)

    scale = package.scale or 1
    job = f"{package.family} x{scale}" if scale > 1 else f"{package.family} denoise"
    fitted = ", fitted to the free VRAM" if fit_vram else ""
    console.info(
        f"{job} ({selected_backend}) on GPU {device_id} at {selected_precision} | "
        f"{tiling} tiles at {tile_size}px{fitted}, batch {batch_size}, overlap {tile_overlap}px "
        f"({overlap_method} blend)"
    )
    console.info("Opening the session, the first run may tune plans or compile shaders...")
    session: PgrtSession | PgrtSessionPool
    try:
        # The CPU tiler feeds `run` one tile shape at a time, so a pool keeps each shape's session warm.
        # Every native layout goes through `run_tiled` on one session instead.
        if tta:
            session = PgrtSessionPool(
                model_path,
                family=package.family,
                backend=selected_backend,
                device_id=device_id,
                precision=selected_precision,
                cache_dir=resolved_cache,
                enable_cuda_graph=enable_cuda_graph,
                dll_dirs=dll_dirs,
                kernel_options=overrides,
            )
        else:
            session = create_pgrt_session(
                model_path,
                family=package.family,
                backend=selected_backend,
                device_id=device_id,
                precision=selected_precision,
                cache_dir=resolved_cache,
                enable_cuda_graph=enable_cuda_graph,
                dll_dirs=dll_dirs,
                kernel_options=overrides,
            )
    except MemoryError as exc:
        raise click.ClickException(
            f"The GPU ran out of memory while preparing {model_path.name}. "
            "Re-run with a smaller --batch-size or --tile-size."
        ) from exc
    except OSError as exc:
        raise click.ClickException(
            f"Could not open {model_path.name}: {exc}\n"
            "If using CUDA or HIP, verify your runtime libraries or pass `--dll-dir` / `--backend vulkan`."
        ) from exc
    except (ImportError, RuntimeError, ValueError) as exc:
        raise click.ClickException(f"Could not open {model_path.name}: {exc}") from exc

    active_backend = session.get_backend() if hasattr(session, "get_backend") else selected_backend
    console.info(f"Using backend: {active_backend}")
    use_fp32_inputs = session_uses_fp32_inputs(session, precision=selected_precision)
    scale_factor = session.scale_factor or 1
    action = "Upscaling" if scale_factor > 1 else "Denoising"

    fitted_tile: int | None = None
    try:
        for candidate in candidates:
            if recursive:
                console.info(f"Processing: {candidate}")

            all_files = [file for file, _, _, _ in file_handler.collect_image_from_folder(candidate)]
            total_files = len(all_files)
            if total_files <= 0:
                console.warning(f"No images found in {candidate}, skipping.")
                continue

            # Keep the recursive folder identity instead of only its leaf name, so two same-named
            # nested folders cannot write into the same output directory.
            real_output = dest_output / candidate.relative_to(path_or_archive) if recursive else dest_output
            real_output.mkdir(parents=True, exist_ok=True)

            progress = console.make_progress()
            task = console.make_task(progress, f"{action} images...", total=total_files)

            with AsyncImageWriter(workers=threads, on_written=partial(progress.advance, task)) as writer:
                for image_file in all_files:
                    output_path = real_output / f"{image_file.stem}.png"

                    img_file = load_image(image_file)
                    if tta:
                        output_image = denoise_single_image_with_overlap(
                            img_file,
                            session,  # type: ignore[arg-type]  # TTA uses the shared CPU tiler.
                            batch_size=batch_size,
                            tile_size=tile_size,
                            tile_overlap=tile_overlap,
                            contrast_stretch=contrast_stretch,
                            tta=True,
                            background=background,
                            use_fp32=use_fp32_inputs,
                            pad_final_batch=True,
                            tiling_policy=tiling_policy,
                        )
                    else:
                        page_tile = tile_size
                        if fit_vram:
                            page_tile = fit_native_tile_size(
                                session,
                                img_file.height,
                                img_file.width,
                                tile_size=tile_size,
                                batch_size=batch_size,
                                tile_overlap=tile_overlap,
                                tiling=tiling,
                                overlap_method=overlap_method,
                            )
                            if page_tile != fitted_tile:
                                console.info(
                                    f"Fitting a {img_file.width}x{img_file.height} page into {page_tile}px tiles"
                                )
                                fitted_tile = page_tile
                        output_image = run_pgrt_tiled_image(
                            img_file,
                            session,  # type: ignore[arg-type]  # The native session owns tiled inference.
                            batch_size=batch_size,
                            tile_size=page_tile,
                            tile_overlap=tile_overlap,
                            tiling=tiling,
                            overlap_method=overlap_method,
                            background=background,
                            contrast_stretch=contrast_stretch,
                        )

                    writer.submit(output_image, output_path)

            console.stop_progress(progress, f"{action} finished for all {total_files} images to {real_output}")
    except MemoryError as exc:
        raise click.ClickException(
            f"The GPU ran out of memory while running {model_path.name}. "
            "Re-run with a smaller --batch-size or --tile-size."
        ) from exc
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise click.ClickException(
                f"The GPU ran out of memory while running {model_path.name}. "
                "Re-run with a smaller --batch-size or --tile-size."
            ) from exc
        raise
    finally:
        session.close()

    if recursive:
        console.info(f"Finished processing {len(candidates)} folders.")
    return 0
