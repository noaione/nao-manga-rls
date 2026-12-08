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

# A full blown "automated" manga processing orchestrator

from __future__ import annotations

import importlib.util
import json
import shutil
import tempfile
from pathlib import Path
from time import time
from typing import Literal, Sequence

import rich_click as click

from .. import file_handler, term
from .._ntypes import VolumeNumberT
from ..orchestrator import *
from ..vapour import vs_find_missing_plugins
from . import options
from ._deco import check_config_first, time_program
from .base import NMangaCommandHandler

console = term.get_console()


def _detect_required_tools(
    actions: "Sequence[Actions]",
    *,
    orchestrator: "OrchestratorConfig",
) -> dict[str, str]:
    """
    Detect all the tools required by the given actions.

    :param actions: The actions that are going to run
    :param orchestrator: The orchestrator configuration
    :return: A mapping of tool name to executable path
    """

    toolsets: dict[str, str] = {}
    tested_pkg: set[str] = set()
    tested_vs_pkg: set[str] = set()
    console.info("Detecting needed tools...")
    for action in actions:
        action_name = action.kind.name
        needed_tools = action.get_tools(orchestrator)
        for tool_name, tool_kind in needed_tools.items():
            match tool_kind:
                case ToolsKind.PACKAGE:
                    if tool_name in tested_pkg:
                        continue
                    test_pkg = importlib.util.find_spec(tool_name)
                    if test_pkg is None:
                        console.error(f"Required package '{tool_name}' for action '{action_name}' not found!")
                        raise click.Abort()
                    tested_pkg.add(tool_name)
                case ToolsKind.BINARY:
                    # Nothing needs an external binary any more; the serik.at toolkit replaced
                    # ImageMagick and exiftool.
                    console.error(f"Unknown tool '{tool_name}' for action '{action_name}'!")
                    raise click.Abort()
                case ToolsKind.VAPOURSYNTH:
                    if tool_name in tested_vs_pkg:
                        continue
                    missing_plugins = vs_find_missing_plugins([tool_name])
                    if missing_plugins:
                        console.error(
                            f"Required vapoursynth plugin '{tool_name}' for action '{action_name}' not found!"
                        )
                        raise click.Abort()
                    tested_vs_pkg.add(tool_name)
    console.info(f"Detected tools: {', '.join(toolsets.keys()) if toolsets else 'None'}")
    console.info(f"Detected packages: {', '.join(tested_pkg) if tested_pkg else 'None'}")
    console.info(f"Detected vapoursynth plugins: {', '.join(tested_vs_pkg) if tested_vs_pkg else 'None'}")
    return toolsets


def _run_volume(
    context: WorkerContext,
    volume: VolumeConfig,
    config: OrchestratorConfig,
    actions: "dict[str, Actions]",
) -> bool:
    """
    Run the whole action chain on a single volume.

    :return: Whether the whole orchestrator run should stop
    """

    skips_mappings: dict[str, SkipActionConfig] = {skips.step: skips for skips in volume.skip_actions}
    volume_start = time()
    volume_interrupted = False
    stop_whole_chain = False
    for action_name, action in actions.items():
        console.info(f" - Running action {action.kind.name}...")
        start_action = time()

        skip_action = skips_mappings.get(action_name)
        context.set_skip_action(skip_action)

        context.terminal.set_space(3)
        try:
            action.run(context, volume, config)
        except OrchestratorInterruptError as interrupt:
            volume_interrupted = True
            stop_whole_chain = interrupt.whole_chain
        finally:
            context.terminal.set_space(0)

        end_action = time()
        if volume_interrupted:
            console.warning(f" - Action {action.kind.name} interrupted the chain in {end_action - start_action:.2f}s")
            break

        console.info(f" - Finished action {action.kind.name} in {end_action - start_action:.2f}s")
        console.enter()

    volume_end = time()
    if volume_interrupted:
        console.info(f"Interrupted volume {volume.number_display} after {volume_end - volume_start:.2f}s")
    else:
        console.info(f"Finished processing volume {volume.number_display} in {volume_end - volume_start:.2f}s")

    return stop_whole_chain


def _validate_target_actions(config: OrchestratorConfig) -> "dict[str, Actions]":
    """
    Ensure every configured action can run without volume metadata.

    :return: The action mapping to run
    :raises click.ClickException: If any action requires volume metadata
    """

    action_maps = config.actions_maps
    blocked = [name for name, action in action_maps.items() if not action.supported_in_target_run]
    if blocked:
        raise click.ClickException(
            "The following action steps require volume metadata and cannot run with `orchestra run-target`: "
            f"{', '.join(blocked)}. Remove them from the configuration action list, or use `orchestra run` instead."
        )
    return action_maps


def _resolve_target_path(config: OrchestratorConfig, root_dir: Path, target: Path) -> tuple[Path, Path]:
    """
    Resolve and validate a ``run-target`` target directory.

    The target has to live inside the configured base path, because most actions derive
    their output directory from ``root_dir / base_path / volume.path``.

    :return: Tuple of (absolute target directory, target relative to the configured base path)
    :raises click.ClickException: If the target is not a valid volume directory inside the base path
    """

    base_dir = (root_dir / Path(config.base_path)).resolve()
    target_dir = target.resolve()
    try:
        relative_path = target_dir.relative_to(base_dir)
    except ValueError:
        raise click.ClickException(f"Target {target_dir} is not inside the configured base path {base_dir}") from None
    if relative_path == Path():
        raise click.ClickException(
            f"Target {target_dir} cannot be the base path itself, pick a specific volume directory"
        )
    return target_dir, relative_path


@click.group(name="orchestra", help="Orchestrator for manga processing")
def orchestractor():
    pass


@orchestractor.command(
    name="gen",
    help="Generate a default orchestrator configuration file",
    cls=NMangaCommandHandler,
)
@click.argument(
    "output_file",
    metavar="OUTPUT_FILE",
    required=True,
    type=click.Path(resolve_path=True, file_okay=True, dir_okay=False, path_type=Path),
)
@options.manga_title
@options.manga_publisher
@options.rls_credit
@options.rls_email
@options.use_bracket_type
@options.manga_volume
@click.option(
    "-mq",
    "--quality",
    "image_quality",
    type=click.Choice(["LQ", "HQ"]),
    default=None,
    help="Image quality of this release.",
    panel="Release Options",
)
@check_config_first
@time_program
def orchestrator_generate(
    output_file: Path,
    manga_title: str,
    manga_publisher: str,
    rls_credit: str,
    rls_email: str,
    bracket_type: Literal["square", "round", "curly"],
    manga_volume: VolumeNumberT | None,
    image_quality: Literal["LQ", "HQ"] | None,
):
    if output_file.exists():
        console.error(f"{output_file} already exists, please remove it first")
        raise click.Abort()

    generated_volumes = []
    if manga_volume is not None:
        if isinstance(manga_volume, tuple):
            raise click.BadParameter("Volume number cannot be an omnibus range here", param_hint="manga_volume")
        if isinstance(manga_volume, float):
            raise click.BadParameter("Volume number cannot be a float", param_hint="manga_volume")
        for vol_num in range(1, manga_volume + 1):
            generated_volumes.append(
                VolumeConfig(
                    number=vol_num,
                    path=f"v{vol_num:02d}",
                    chapters=[],
                    quality=image_quality,
                )  # type: ignore
            )
    else:
        generated_volumes.append(
            VolumeConfig(
                number=1,
                path="v01",
                chapters=[],
                quality=image_quality,
            )  # type: ignore
        )

    config = OrchestratorConfig(
        title=manga_title,
        publisher=manga_publisher,
        base_path="source",
        credit=rls_credit,
        email=rls_email,
        bracket_type=bracket_type,
        volumes=generated_volumes,
        actions=[
            # Simple shift name
            ActionShiftName(start=0),  # type: ignore
            # Then use daiz-renamer
            ActionRename(),  # type: ignore
        ],
    )  # type: ignore

    # Pre-serialize to include schema info
    data = config.model_dump(exclude_none=True)
    initial_data = {
        "$schema": "https://raw.githubusercontent.com/noaione/nao-manga-rls/refs/heads/master/orchestrator.jsonschema"
    }
    # Merge with data, so this will make $schema be first
    data = {**initial_data, **data}

    dumped_data = json.dumps(data, indent=4, cls=CustomJSONEncoder)

    with output_file.open("w", encoding="utf-8") as f:
        f.write(dumped_data)

    console.info(f"Generated default orchestrator configuration to {output_file}")
    return 0


@orchestractor.command(
    name="run",
    help="Run the orchestrator with the given configuration file",
    cls=NMangaCommandHandler,
)
@click.argument(
    "input_file",
    metavar="INPUT_FILE",
    required=True,
    type=click.Path(resolve_path=True, file_okay=True, dir_okay=False, path_type=Path),
)
@check_config_first
@time_program
def orchestrator_runner(
    input_file: Path,
):
    if not input_file.exists():
        console.error(f"{input_file} does not exist, please provide a valid file")
        raise click.Abort()

    with input_file.open("r", encoding="utf-8") as f:
        config = OrchestratorConfig.model_validate_json(f.read(), strict=True)

    console.info(f"Running orchestrator for {config.title}...")
    full_base = input_file.resolve().parent

    toolsets = _detect_required_tools(
        config.actions,
        orchestrator=config,
    )

    input_dir = full_base / Path(config.base_path)
    stop_whole_chain = False
    for volume in config.volumes:
        chapter_path = input_dir / Path(volume.path)
        if not chapter_path.exists():
            console.warning(f"Volume path {chapter_path} does not exist, skipping...")
            continue
        if not chapter_path.is_dir():
            console.warning(f"Volume path {chapter_path} is not a directory, skipping...")
            continue

        console.info(f"Processing volume {volume.number_display} {chapter_path}...")

        context = WorkerContext(
            root_dir=full_base,
            current_dir=chapter_path,
            terminal=console,
            toolsets=toolsets,
        )

        stop_whole_chain = _run_volume(context, volume, config, config.actions_maps)
        if stop_whole_chain:
            console.warning("Interrupting the whole action chain, stopping the orchestrator...")
            break

    if stop_whole_chain:
        console.info("Orchestrator stopped early due to interrupt.")
    else:
        console.info("Orchestrator finished all tasks.")


@orchestractor.command(
    name="process",
    help="Run an image action chain on a folder, optionally including nested folders",
    cls=NMangaCommandHandler,
)
@click.option(
    "--config",
    "config_file",
    required=True,
    type=click.Path(exists=True, resolve_path=True, file_okay=True, dir_okay=False, path_type=Path),
    help="Orchestrator configuration containing the actions to run",
)
@click.option(
    "-o",
    "--output",
    required=True,
    type=click.Path(resolve_path=True, file_okay=False, path_type=Path),
    help="Output folder for processed images",
)
@options.recursive
@click.argument(
    "input_dir",
    type=click.Path(exists=True, resolve_path=True, file_okay=False, path_type=Path),
)
@check_config_first
@time_program
def orchestrator_process(config_file: Path, output: Path, recursive: bool, input_dir: Path) -> None:
    """Process image folders using the configured action chain."""
    config = OrchestratorConfig.model_validate_json(config_file.read_text(encoding="utf-8"), strict=True)
    supported = {
        ActionKind.SPREADS,
        ActionKind.COLOR_DETECT,
        ActionKind.DENOISE,
        ActionKind.UPSCALE,
        ActionKind.AUTOLEVEL,
        ActionKind.LEVEL,
        ActionKind.RESCALE,
        ActionKind.POSTERIZE,
        ActionKind.MOVE_COLOR,
        ActionKind.COLOR_JPEGIFY,
        ActionKind.JPEGIFY,
        ActionKind.JXLIFY,
        ActionKind.OPTIMIZE,
        ActionKind.SHIFT_RENAME,
    }
    for action in config.actions:
        if action.kind not in supported:
            raise click.ClickException(f"Action {action.kind.value} is not supported by orchestra process")
        if isinstance(action, ActionSpreads) and not action.detect:
            raise click.ClickException("The spreads action requires detect: true for orchestra process")
        for field in ("base_path", "source_path"):
            value = getattr(action, field, None)
            if value is not None and (Path(value).is_absolute() or ".." in Path(value).parts):
                raise click.ClickException(
                    f"Action {action.kind.value} requires a relative {field} inside its workspace"
                )

    if output == input_dir or output.is_relative_to(input_dir) or input_dir.is_relative_to(output):
        raise click.ClickException("The input and output folders must not overlap")

    folders = [input_dir]
    if recursive:
        folders.extend(sorted(path for path in input_dir.rglob("*") if path.is_dir() and not path.is_symlink()))
    folders = [
        folder
        for folder in folders
        if any(image.is_file() for image, _, _, _ in file_handler.collect_image_from_folder(folder))
    ]
    if not folders:
        raise click.ClickException(f"No images found in {input_dir}")

    toolsets = _detect_required_tools(config.actions, orchestrator=config)
    output.mkdir(parents=True, exist_ok=True)
    for folder in folders:
        relative = folder.relative_to(input_dir)
        console.info(f"Processing {folder}...")
        with tempfile.TemporaryDirectory(prefix=".nchestra-", dir=output) as temp_dir:
            root = Path(temp_dir)
            staged = root / "_input"
            staged.mkdir()
            for image, _, _, _ in file_handler.collect_image_from_folder(folder):
                if image.is_file():
                    shutil.copy2(image, staged / image.name)
            volume = build_target_volume(".")
            context = WorkerContext(root_dir=root, current_dir=staged, terminal=console, toolsets=toolsets)
            if _run_volume(context, volume, config, config.actions_maps):
                console.warning("Orchestrator stopped early due to interrupt.")
                return
            images = [image for image, _, _, _ in file_handler.collect_image_from_folder(context.current_dir)]
            if not images:
                raise click.ClickException(f"No output images produced for {folder}")
            destination = output / relative
            for image in images:
                if (destination / image.name).exists():
                    raise click.ClickException(f"Output file already exists: {destination / image.name}")
            destination.mkdir(parents=True, exist_ok=True)
            for image in images:
                with image.open("rb") as source, (destination / image.name).open("xb") as target:
                    shutil.copyfileobj(source, target)


@orchestractor.command(
    name="run-target",
    help="Run the orchestrator action chain on a single target directory",
    cls=NMangaCommandHandler,
)
@click.option(
    "--config",
    "config_file",
    metavar="CONFIG_FILE",
    required=True,
    type=click.Path(exists=True, resolve_path=True, file_okay=True, dir_okay=False, path_type=Path),
    help="Path to the orchestrator configuration file",
)
@click.argument(
    "target",
    metavar="TARGET_DIR",
    required=True,
    type=click.Path(exists=True, resolve_path=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.option(
    "-vol",
    "--volume",
    "manga_volume",
    type=options.VOLUME_NUMBER,
    default=None,
    help=(
        "The volume number of the target, supports omnibus range like `1-2`. "
        "When not provided, the target is treated as a oneshot."
    ),
    panel="Release Options",
)
@click.option(
    "-oshot",
    "--is-oneshot",
    "is_oneshot",
    is_flag=True,
    default=False,
    help="Treat the target as a oneshot, this will not add volume to the filename",
    panel="Release Options",
)
@click.option(
    "-r",
    "--revision",
    "rls_revision",
    type=click.IntRange(min=1, max_open=True),
    default=1,
    show_default=True,
    help="The revision of the release, if the number 1 provided it will not put in the filename",
    panel="Release Options",
)
@click.option(
    "-ex",
    "--extra-meta",
    "rls_extra_metadata",
    default=None,
    required=False,
    help="Extra metadata to add to the archive filename",
    panel="Release Options",
)
@click.option(
    "--dry-run",
    "dry_run",
    is_flag=True,
    default=False,
    help="Only show what each action would do without touching any file",
    panel="Execution Options",
)
@check_config_first
@time_program
def orchestrator_run_target(
    config_file: Path,
    target: Path,
    manga_volume: VolumeNumberT | None,
    is_oneshot: bool,
    rls_revision: int,
    rls_extra_metadata: str | None,
    dry_run: bool,
):
    with config_file.open("r", encoding="utf-8") as f:
        config = OrchestratorConfig.model_validate_json(f.read(), strict=True)

    # The action list is shared with `orchestra run`, so refuse up-front instead of
    # failing halfway through the chain.
    action_maps = _validate_target_actions(config)

    root_dir = config_file.resolve().parent
    target_dir, relative_path = _resolve_target_path(config, root_dir, target)

    volume = build_target_volume(
        relative_path.as_posix(),
        number=manga_volume,
        oneshot=is_oneshot,
        revision=rls_revision,
        extra_text=rls_extra_metadata,
    )
    console.info(f"Running orchestrator for {config.title} on {target_dir}...")
    if volume.oneshot:
        console.info("Treating the target as a oneshot, no volume number will be added to generated filenames.")
    else:
        console.info(f"Treating the target as volume {volume.number_display}.")

    toolsets = _detect_required_tools(
        list(action_maps.values()),
        orchestrator=config,
    )

    context = WorkerContext(
        root_dir=root_dir,
        current_dir=target_dir,
        terminal=console,
        toolsets=toolsets,
        dry_run=dry_run,
    )

    # Most actions derive their output directory from `root_dir / base_path / volume.path`,
    # so this has to line up with the requested target exactly.
    resolved_volume_dir = (root_dir / Path(config.base_path) / Path(volume.path)).resolve()
    if resolved_volume_dir != target_dir:
        raise click.ClickException(
            f"Resolved volume directory {resolved_volume_dir} does not match target {target_dir}"
        )

    stop_whole_chain = _run_volume(context, volume, config, action_maps)

    if stop_whole_chain:
        console.info("Orchestrator stopped early due to interrupt.")
    else:
        console.info("Orchestrator finished all tasks.")


@orchestractor.command(
    name="validate",
    help="Validate the orchestrator configuration file",
    cls=NMangaCommandHandler,
)
@click.argument(
    "input_file",
    metavar="INPUT_FILE",
    required=True,
    type=click.Path(resolve_path=True, file_okay=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--simulate",
    is_flag=True,
    default=False,
    show_default=True,
)
@check_config_first
@time_program
def orchestrator_validate(
    input_file: Path,
    simulate: bool,
):
    if not input_file.exists():
        console.error(f"{input_file} does not exist, please provide a valid file")
        raise click.Abort()

    with input_file.open("r", encoding="utf-8") as f:
        config = OrchestratorConfig.model_validate_json(f.read(), strict=True)

    console.info(f"Orchestrator configuration for {config.title} is valid!")

    if not simulate:
        return

    full_base = input_file.resolve().parent
    console.info(f" - Title: {config.title}")
    console.info(f" - Publisher: {config.publisher}")
    console.info(f" - Credit: {config.credit}")
    console.info(f" - Bracket Type: {config.bracket_type}")
    console.info(f" - Email: {config.email}")
    console.info(f" - Base Path: {config.base_path}")

    # Simulate the volume processing
    console.info(f" - Volumes: {len(config.volumes)}")
    for volume in config.volumes:
        console.info(f"   - Volume {volume.number_display}:")
        console.info(f"     - Path: {volume.path}")
        if volume.title:
            console.info(f"     - Title: {volume.title}")
        console.info(f"     - Year: {volume.year}")
        console.info(f"     - Publication: {volume.pub_type}")
        console.info(f"     - Quality: {volume.quality}")
        console.info(f"     - Revision: {volume.revision}")
        console.info(f"     - Oneshot: {'Yes' if volume.oneshot else 'No'}")
        console.info(f"     - Colors: Page {', Page '.join(map(str, volume.colors)) if volume.colors else 'None'}")
        console.info(f"     - Spreads: {len(volume.spreads) if volume.spreads else 0} total")
        for first, second in volume.spreads:
            total_spreads = len(range(first, second + 1))
            console.info(f"       - Spread Pages: p{first:03d}-{second:03d} ({total_spreads} pages)")
        console.info(f"     - Chapters: {len(volume.chapters)} total")
        chapter_ranges = volume.to_chapter_ranges()
        for chapter in chapter_ranges:
            console.info(f"       - Chapter {chapter.number}")
            console.info(f"        - Page number: p{chapter.page_num_str}")
            if chapter.name:
                console.info(f"        - Title: {chapter.name}")
        if volume.extra_text:
            console.info(f"     - Extra Text: {volume.extra_text}")
        if volume.skip_actions:
            console.info(f"     - Skip Actions: {len(volume.skip_actions)}")
            for skip in volume.skip_actions:
                console.info(f"       - Step: {skip.step}, Action: {skip.action.name}, Pages: {skip.pages}")

    console.enter()
    console.info(f" - Actions: {len(config.actions)} actions defined")
    input_dir = full_base / Path(config.base_path)
    # Use first volume
    first_vol = config.volumes[0]
    chapter_path = input_dir / Path(first_vol.path)

    context = WorkerContext(
        root_dir=full_base,
        current_dir=chapter_path,
        terminal=console,
        toolsets={},
        dry_run=True,
    )
    for action_name, action in config.actions_maps.items():
        console.info(f'   - Action "{action_name}" ({action.kind.name}):')
        console.info(f"     >> Input Path: {context.current_dir}")
        console.set_space(5)

        action.run(context, first_vol, config)
        console.set_space(0)
        context.terminal = console
        console.enter()
