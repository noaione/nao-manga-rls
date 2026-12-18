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

# pemulih-gambar-rt native runtime: package inspection and multi-backend session management.
#
# `pemulih_gambar` is an optional extra, so nothing here imports it at module level.

from __future__ import annotations

import functools
import json
import os
import sys
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, Protocol, cast

__all__ = (
    "PGRT_BACKENDS",
    "PGRT_CHECKPOINT_SUFFIXES",
    "PGRT_FAMILIES",
    "PGRT_OVERLAP_METHODS",
    "PGRT_PRECISIONS",
    "PGRT_TILINGS",
    "Dat2Details",
    "EsrganDetails",
    "FdatDetails",
    "FiGSRDetails",
    "GFISRv2Details",
    "GateRV2Details",
    "GateRV3Details",
    "MoESRDetails",
    "MoSRDetails",
    "PgrtBackend",
    "PgrtOverlapMethod",
    "PgrtPackageDetails",
    "PgrtPackageInfo",
    "PgrtPrecision",
    "PgrtSection",
    "PgrtSession",
    "PgrtSessionPool",
    "PgrtTiling",
    "SMoSRDetails",
    "SpanDetails",
    "build_kernel_options",
    "create_pgrt_session",
    "describe_package",
    "export_ummodel",
    "fit_native_tile_size",
    "get_pgrt",
    "parse_kernel_options",
    "pgrt_tiling_constraints",
    "preload_pgrt_libraries",
    "read_ummodel",
    "recommended_kernel_options",
    "resolve_pgrt_library_dirs",
    "resolve_precision",
    "run_pgrt_tiled_image",
    "session_uses_fp32_inputs",
)

PgrtPrecision = Literal["mixed", "fp16", "fp32"]
"""The precision modes `pemulih_gambar.SessionOptions` accepts."""

PGRT_PRECISIONS: tuple[PgrtPrecision, ...] = ("mixed", "fp16", "fp32")
"""Every precision mode, in the order help output lists them."""

PgrtBackend = Literal["auto", "cuda", "hip", "vulkan"]
"""The GPU backends `pemulih_gambar.SessionOptions` accepts."""

PGRT_BACKENDS: tuple[PgrtBackend, ...] = ("auto", "cuda", "hip", "vulkan")
"""Every GPU backend, in the order help output lists them."""

PgrtTiling = Literal["fixed", "variable", "even", "fewest-even"]
"""The page layouts `pemulih_gambar.InferenceSession.run_tiled` accepts."""

PGRT_TILINGS: tuple[PgrtTiling, ...] = ("fixed", "variable", "even", "fewest-even")
"""Every page layout, in the order help output lists them."""

PgrtOverlapMethod = Literal["centered", "linear"]
"""How two overlapping tiles blend; `centered` caps the blend at half the tile's body."""

PGRT_OVERLAP_METHODS: tuple[PgrtOverlapMethod, ...] = ("centered", "linear")
"""Every overlap blend, in the order help output lists them."""

PGRT_FAMILIES: tuple[str, ...] = (
    "gaterv3",
    "gaterv2",
    "moesr",
    "gfisrv2",
    "smosr",
    "figsr",
    "mosr",
    "esrgan",
    "dat2",
    "span",
    "fdat",
)
"""The kernel families a `.ummodel` package can declare."""

PGRT_CHECKPOINT_SUFFIXES: tuple[str, ...] = (".safetensors", ".pth", ".pt", ".ckpt")
"""Every checkpoint format the exporter reads."""

_RECOMMENDED_CUDA_KERNEL_OPTIONS: dict[str, dict[str, int]] = {
    # Every family spells its CUDA switches out instead of relying on runtime defaults so a
    # runtime upgrade cannot change behaviour silently.
    "gaterv3": {"fuse_gate_pool": 1, "tune_projections": 1, "fuse_silu": 1, "fp16_conv_accum": 1},
    "gaterv2": {"tune_plans": 1},
    "moesr": {"fused_gate": 1},
    "gfisrv2": {"fused_conv": 1},
}

_PRECISION_CUDA_KERNEL_OPTIONS: dict[tuple[str, str], dict[str, int]] = {
    ("smosr", "fp16"): {"tune_convolutions": 1, "fuse_silu": 1},
    ("smosr", "mixed"): {"tune_convolutions": 1, "fuse_silu": 1},
    ("smosr", "fp32"): {},
    ("figsr", "fp16"): {"tune_convolutions": 1, "fuse_expand_gate": 1, "fuse_spatial_branch": 1},
    ("figsr", "mixed"): {"tune_convolutions": 1, "fuse_row_gate": 1, "fuse_expand_gate": 1, "fuse_spatial_branch": 1},
    ("figsr", "fp32"): {"tune_convolutions": 1, "fp32_nchw": 1},
    # MoSR runs its fused gate on every path, and only FP16 has the depthwise convolutions it speeds up.
    ("mosr", "fp16"): {"fused_gate": 1, "dw_fp16": 1},
    ("mosr", "mixed"): {"fused_gate": 1},
    ("mosr", "fp32"): {},
    # GFISRv2 only fuses its convolution for mixed precision and FP16.
    ("gfisrv2", "fp32"): {"fused_conv": 1},
}

_RECOMMENDED_VULKAN_KERNEL_OPTIONS: dict[str, int] = {
    "cooperative_matrix": 1,
    "coopmat_halo": 1,
    "fp16_accumulation": 1,
}

# On CUDA, GateRV2 and MoESR only implement mixed and fp16; HIP and Vulkan support fp32 for all families.
_CUDA_NO_FP32_FAMILIES = frozenset({"gaterv2", "moesr"})

_MIN_TILE_SIZES: dict[str, int] = {
    "moesr": 2,
    "smosr": 3,
    "figsr": 6,
}
"""Minimum spatial input dimension required by families with internal reflection padding."""


class PgrtSession(Protocol):
    """The part of an open `pemulih_gambar.InferenceSession` the shared tiler uses."""

    scale_factor: int
    context: int

    def get_inputs(self) -> list[Any]: ...

    def get_outputs(self) -> list[Any]: ...

    def get_backend(self) -> str: ...

    def get_session_info(self) -> dict[str, Any]: ...

    def run(self, output_names: Sequence[str] | None, input_feed: Mapping[str, Any]) -> list[Any]: ...

    def run_tiled(
        self,
        image: Any,
        *,
        tile_size: int,
        batch_size: int,
        overlap: int = 0,
        tiling: PgrtTiling = "fixed",
        overlap_method: PgrtOverlapMethod = "centered",
        background: Literal["white", "black"] = "white",
    ) -> Any: ...

    def close(self) -> None: ...


@functools.lru_cache(maxsize=1)
def get_pgrt() -> ModuleType:
    """
    Import the `pemulih_gambar` runtime once.

    :return: The imported module
    :raises ImportError: If the runtime is not installed, with the install command in the message
    """
    try:
        import pemulih_gambar  # pyrefly: ignore[missing-import]
    except ImportError as exc:
        raise ImportError(
            "pemulih-gambar-rt is required for the `nmanga pgrt` commands. Install it with "
            "`pip install nmanga[denoiser]`."
        ) from exc
    return pemulih_gambar


@dataclass(frozen=True)
class PgrtSection:
    """One entry of the package's section table."""

    id: int
    """The section kind, `1` architecture, `2` schedule, `3` weights and `4` checkpoint."""

    name: str
    """Its name as the runtime spells it."""

    length: int
    """Its size in bytes."""


@dataclass(frozen=True)
class GateRV3Details:
    """The GateRV3 payload: a fixed 1x topology with a declared operation schedule."""

    tensors: int
    operations: int
    weight_bytes: int
    op_kinds: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class GateRV2Details:
    """The GateRV2 payload: encoder and decoder depths around latent attention blocks."""

    encoder_depths: tuple[int, ...]
    decoder_depths: tuple[int, ...]
    latent_blocks: int
    attention_eps: float
    parameters: int
    weight_bytes: int


@dataclass(frozen=True)
class MoESRDetails:
    """The MoESR payload: groups of full- and reduced-resolution blocks."""

    groups: int
    full_blocks: int
    reduced_blocks: int
    full_hidden: int
    reduced_hidden: int
    weight_bytes: int


@dataclass(frozen=True)
class GFISRv2Details:
    """The GFISRv2 payload: a 4x Fourier block stack."""

    blocks: int
    hidden_channels: int
    fourier_channels: int
    weight_bytes: int


@dataclass(frozen=True)
class SMoSRDetails:
    """The SMoSR payload: a 2x direct pixel-shuffle stack with three block stages."""

    reflection_padding: int
    first_blocks: int
    middle_blocks: int
    end_blocks: int
    weight_bytes: int


@dataclass(frozen=True)
class FiGSRDetails:
    """The FiGSR payload: a 2x Fourier and dense spatial block stack."""

    reflection_padding: int
    blocks_per_group: int
    hidden_channels: int
    fourier_channels: int
    square_kernel: int
    band_kernel: int
    weight_bytes: int


@dataclass(frozen=True)
class MoSRDetails:
    """The MoSR payload: a pixel-shuffle block stack with a GPS or DySample tail."""

    blocks: int
    dim: int
    hidden: int
    kernel_size: int
    upsampler: str
    dysample_groups: int
    weight_bytes: int


@dataclass(frozen=True)
class EsrganDetails:
    """The ESRGAN payload: RRDBNet blocks with optional pixel-unshuffle input."""

    shuffle_factor: int
    num_blocks: int
    num_filters: int
    growth_channels: int
    upsample_stages: int
    flags: int
    weight_bytes: int


@dataclass(frozen=True)
class Dat2Details:
    """The DAT2 payload: dual aggregation transformer blocks."""

    embed_dim: int
    residual_groups: int
    depth: int
    heads: int
    split_h: int
    split_w: int
    hidden_channels: int
    feature_channels: int
    weight_bytes: int


@dataclass(frozen=True)
class SpanDetails:
    """The SPAN payload: swift parameter-free attention network."""

    blocks: int
    weight_bytes: int


@dataclass(frozen=True)
class FdatDetails:
    """The FDAT payload: fast dual-attention transformer."""

    unshuffle: int
    embed_dim: int
    heads: int
    groups: int
    depth: int
    ffn_dim: int
    aim_dim: int
    weight_bytes: int


PgrtPackageDetails = (
    GateRV3Details
    | GateRV2Details
    | MoESRDetails
    | GFISRv2Details
    | SMoSRDetails
    | FiGSRDetails
    | MoSRDetails
    | EsrganDetails
    | Dat2Details
    | SpanDetails
    | FdatDetails
)
"""The family-specific half of a package header."""


@dataclass(frozen=True)
class PgrtPackageInfo:
    """What a `.ummodel` package declares, normalized away from the runtime's own dataclasses."""

    path: Path
    """The package that was read."""

    version: int
    """The container format version."""

    family_id: int
    """The numeric kernel family, reported when this build does not know its name."""

    family: str | None
    """The kernel family, `None` when the package declares one this build does not know."""

    schema: int
    """The payload schema version."""

    size: int
    """The package size in bytes."""

    digest: str
    """The SHA-256 digest recorded in the package header."""

    sections: tuple[PgrtSection, ...] = ()
    """The section table, in file order."""

    scale: int | None = None
    """The upscale factor the package declares, `1` for a denoiser."""

    in_channels: int | None = None
    """The number of channels the package reads."""

    out_channels: int | None = None
    """The number of channels the package returns."""

    alignment: int | None = None
    """The tile alignment the package pads to, `None` when it does not declare one."""

    base_channels: int | None = None
    """The width of the first convolution."""

    checkpoint: str | None = None
    """The checkpoint the package was exported from, when the payload records it."""

    details: PgrtPackageDetails | None = None
    """The family-specific payload, `None` when this build cannot read it."""

    problems: tuple[str, ...] = ()
    """Why the installed runtime refuses the package; empty when it can open it."""

    @property
    def supported(self) -> bool:
        """Whether the installed runtime can open this package."""
        return not self.problems


def _payload_details(family: str | None, payload: Any) -> PgrtPackageDetails | None:
    """Read the family-specific half of a payload, `None` when the runtime could not parse it."""
    if payload is None:
        return None
    if family == "gaterv3":
        return GateRV3Details(
            tensors=int(payload.tensors),
            operations=int(payload.operations),
            weight_bytes=int(payload.weight_bytes),
            op_kinds=tuple((str(name), int(count)) for name, count in payload.op_kinds.items()),
        )
    if family == "gaterv2":
        return GateRV2Details(
            encoder_depths=tuple(int(depth) for depth in payload.encoder_depths),
            decoder_depths=tuple(int(depth) for depth in payload.decoder_depths),
            latent_blocks=int(payload.latent_blocks),
            attention_eps=float(payload.attention_eps),
            parameters=int(payload.parameters),
            weight_bytes=int(payload.weight_bytes),
        )
    if family == "moesr":
        return MoESRDetails(
            groups=int(payload.groups),
            full_blocks=int(payload.full_blocks),
            reduced_blocks=int(payload.reduced_blocks),
            full_hidden=int(payload.full_hidden),
            reduced_hidden=int(payload.reduced_hidden),
            weight_bytes=int(payload.weight_bytes),
        )
    if family == "gfisrv2":
        return GFISRv2Details(
            blocks=int(payload.blocks),
            hidden_channels=int(payload.hidden_channels),
            fourier_channels=int(payload.fourier_channels),
            weight_bytes=int(payload.weight_bytes),
        )
    if family == "smosr":
        return SMoSRDetails(
            reflection_padding=int(payload.reflection_padding),
            first_blocks=int(payload.first_blocks),
            middle_blocks=int(payload.middle_blocks),
            end_blocks=int(payload.end_blocks),
            weight_bytes=int(payload.weight_bytes),
        )
    if family == "figsr":
        return FiGSRDetails(
            reflection_padding=int(payload.reflection_padding),
            blocks_per_group=int(payload.blocks_per_group),
            hidden_channels=int(payload.hidden_channels),
            fourier_channels=int(payload.fourier_channels),
            square_kernel=int(payload.square_kernel),
            band_kernel=int(payload.band_kernel),
            weight_bytes=int(payload.weight_bytes),
        )
    if family == "mosr":
        return MoSRDetails(
            blocks=int(payload.blocks),
            dim=int(payload.dim),
            hidden=int(payload.hidden),
            kernel_size=int(payload.kernel_size),
            upsampler=str(payload.upsampler),
            dysample_groups=int(payload.dysample_groups),
            weight_bytes=int(payload.weight_bytes),
        )
    if family == "esrgan":
        return EsrganDetails(
            shuffle_factor=int(payload.shuffle_factor),
            num_blocks=int(payload.num_blocks),
            num_filters=int(payload.num_filters),
            growth_channels=int(payload.growth_channels),
            upsample_stages=int(payload.upsample_stages),
            flags=int(payload.flags),
            weight_bytes=int(payload.weight_bytes),
        )
    if family == "dat2":
        return Dat2Details(
            embed_dim=int(payload.embed_dim),
            residual_groups=int(payload.residual_groups),
            depth=int(payload.depth),
            heads=int(payload.heads),
            split_h=int(payload.split_h),
            split_w=int(payload.split_w),
            hidden_channels=int(payload.hidden_channels),
            feature_channels=int(payload.feature_channels),
            weight_bytes=int(payload.weight_bytes),
        )
    if family == "span":
        return SpanDetails(
            blocks=int(payload.blocks),
            weight_bytes=int(payload.weight_bytes),
        )
    if family == "fdat":
        return FdatDetails(
            unshuffle=int(payload.unshuffle),
            embed_dim=int(payload.embed_dim),
            heads=int(payload.heads),
            groups=int(payload.groups),
            depth=int(payload.depth),
            ffn_dim=int(payload.ffn_dim),
            aim_dim=int(payload.aim_dim),
            weight_bytes=int(payload.weight_bytes),
        )
    return None


def _normalize_package(info: Any) -> PgrtPackageInfo:
    """Flatten a `pemulih_gambar.ModelInfo` and its family payload into :class:`PgrtPackageInfo`."""
    payload = info.payload
    return PgrtPackageInfo(
        path=Path(info.path),
        version=int(info.version),
        family_id=int(info.family),
        family=info.family_name,
        schema=int(info.schema),
        size=int(info.size),
        digest=str(info.digest),
        sections=tuple(
            PgrtSection(id=int(section.id), name=str(section.name), length=int(section.length))
            for section in info.sections
        ),
        scale=getattr(payload, "scale", None),
        in_channels=getattr(payload, "input_channels", None),
        out_channels=getattr(payload, "output_channels", None),
        alignment=getattr(payload, "alignment", None),
        base_channels=getattr(payload, "base_channels", None),
        checkpoint=getattr(payload, "checkpoint", None),
        details=_payload_details(info.family_name, payload),
        problems=tuple(info.problems),
    )


def read_ummodel(model_path: str | Path) -> PgrtPackageInfo:
    """
    Read a `.ummodel` header without initializing any GPU runtime.

    :param model_path: The package to inspect
    :return: The normalized description of the package
    :raises ImportError: If `pemulih_gambar` is not installed
    :raises ValueError: If the file is not a well-formed `.ummodel` package
    """
    pgrt = get_pgrt()
    return _normalize_package(pgrt.peek_model(Path(model_path).expanduser()))


def _format_size(size: int) -> str:
    """Render a byte count with the exact byte count."""
    for unit, scale in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if size >= scale:
            return f"{size / scale:.2f} {unit} ({size:,} bytes)"
    return f"{size:,} bytes"


def describe_package(info: PgrtPackageInfo) -> list[str]:
    """
    Render one package as report lines.

    :param info: The package to describe
    :return: One line per fact, with the runtime's problems last
    """
    family = info.family or f"kernel family {info.family_id}"
    state = "supported" if info.supported else "unsupported"
    lines = [
        f"{info.path}: {family} schema {info.schema}, {state}",
        f"  {_format_size(info.size)}, sha256 {info.digest}",
    ]
    lines.extend(f"  section {section.id} {section.name}: {_format_size(section.length)}" for section in info.sections)

    if info.in_channels is not None and info.out_channels is not None and info.scale is not None:
        geometry = f"  {info.in_channels} -> {info.out_channels} channels, x{info.scale} scale"
        if info.alignment is not None:
            geometry += f", {info.alignment}-pixel padding"
        if info.base_channels is not None:
            geometry += f", {info.base_channels} base channels"
        lines.append(geometry)

    details = info.details
    if isinstance(details, GateRV3Details):
        lines.append(
            f"  {details.tensors} tensors, {details.operations} operations, "
            f"{_format_size(details.weight_bytes)} of weights"
        )
        if details.op_kinds:
            lines.append("  operations: " + ", ".join(f"{name} {count}" for name, count in details.op_kinds))
    elif isinstance(details, GateRV2Details):
        lines.append(
            f"  encoder {details.encoder_depths}, decoder {details.decoder_depths}, "
            f"{details.latent_blocks} latent attention blocks (eps {details.attention_eps:g})"
        )
        lines.append(f"  {details.parameters} FP32 parameters, {_format_size(details.weight_bytes)} of weights")
    elif isinstance(details, MoESRDetails):
        lines.append(
            f"  {details.groups} groups of {details.full_blocks} full-resolution and "
            f"{details.reduced_blocks} reduced-resolution blocks"
        )
        lines.append(
            f"  full {details.full_hidden} and reduced {details.reduced_hidden} hidden channels, "
            f"{_format_size(details.weight_bytes)} of weights"
        )
    elif isinstance(details, GFISRv2Details):
        lines.append(
            f"  {details.blocks} blocks, {details.hidden_channels} hidden and "
            f"{details.fourier_channels} Fourier channels"
        )
        lines.append(f"  {_format_size(details.weight_bytes)} of weights")
    elif isinstance(details, SMoSRDetails):
        lines.append(
            f"  {details.first_blocks} + {details.middle_blocks} + {details.end_blocks} blocks, "
            f"{details.reflection_padding}-pixel reflection padding"
        )
        lines.append(f"  {_format_size(details.weight_bytes)} of weights")
    elif isinstance(details, FiGSRDetails):
        lines.append(
            f"  2 groups of {details.blocks_per_group} blocks, {details.hidden_channels} hidden and "
            f"{details.fourier_channels} Fourier channels"
        )
        lines.append(
            f"  {details.square_kernel}x{details.square_kernel} and 1x{details.band_kernel} spatial kernels, "
            f"{details.reflection_padding}-pixel reflection padding"
        )
        lines.append(f"  {_format_size(details.weight_bytes)} of weights")
    elif isinstance(details, MoSRDetails):
        lines.append(
            f"  {details.blocks} blocks, {details.dim} dim and {details.hidden} hidden channels, "
            f"{details.kernel_size}x{details.kernel_size} depthwise kernels"
        )
        upsampler = f"  {details.upsampler} upsampler"
        if details.dysample_groups:
            upsampler += f" using {details.dysample_groups} DySample groups per axis"
        lines.append(f"{upsampler}, {_format_size(details.weight_bytes)} of weights")
    elif isinstance(details, EsrganDetails):
        lines.append(
            f"  {details.num_blocks} RRDB blocks, {details.num_filters} filters, "
            f"{details.growth_channels} growth channels, {details.upsample_stages} upsample stages"
            + (f", {details.shuffle_factor}x unshuffle" if details.shuffle_factor > 1 else "")
        )
        lines.append(f"  {_format_size(details.weight_bytes)} of weights")
    elif isinstance(details, Dat2Details):
        lines.append(
            f"  embed {details.embed_dim}, {details.residual_groups} groups x {details.depth} blocks, "
            f"{details.heads} heads, {details.split_h}x{details.split_w} split"
        )
        lines.append(
            f"  {details.hidden_channels} hidden and {details.feature_channels} feature channels, "
            f"{_format_size(details.weight_bytes)} of weights"
        )
    elif isinstance(details, SpanDetails):
        lines.append(f"  {details.blocks} blocks, {_format_size(details.weight_bytes)} of weights")
    elif isinstance(details, FdatDetails):
        scale_line = f"  x{info.scale} scale" if info.scale is not None else "  FDAT"
        if details.unshuffle > 1:
            scale_line += f", {details.unshuffle}x unshuffle"
        lines.append(scale_line)
        lines.append(
            f"  embed {details.embed_dim}, {details.groups} groups x {details.depth} blocks, "
            f"{details.heads} heads, ffn {details.ffn_dim}, aim {details.aim_dim}"
        )
        lines.append(f"  {_format_size(details.weight_bytes)} of weights")

    if info.checkpoint:
        lines.append(f"  checkpoint: {info.checkpoint}")
    lines.extend(f"  problem: {problem}" for problem in info.problems)
    return lines


def _resolve_active_backend(
    backend: PgrtBackend, family: str | None, precision: str
) -> Literal["cuda", "hip", "vulkan"] | None:
    """Resolve `auto` to the provider `pemulih-gambar-rt` will open so kernel options match it."""
    if backend in ("cuda", "hip", "vulkan"):
        return backend
    try:
        pgrt = get_pgrt()
    except ImportError:
        return None
    available_fn = getattr(pgrt, "available_providers", None)
    if not callable(available_fn):
        return None
    available = list(available_fn())
    if precision == "fp32" and family in _CUDA_NO_FP32_FAMILIES:
        available = [provider for provider in available if provider != "cuda"]
    for candidate in ("cuda", "hip", "vulkan"):
        if candidate in available:
            return candidate
    return None


def recommended_kernel_options(
    family: str | None,
    precision: str = "fp16",
    *,
    backend: PgrtBackend = "cuda",
) -> dict[str, int]:
    """
    The kernel switches recommended for a family, precision, and backend.

    CUDA switches are returned only when CUDA is selected or active under `auto`, and Vulkan
    switches (`cooperative_matrix`, `coopmat_halo`, `fp16_accumulation`) when Vulkan is active.

    :param family: The `family_name` a package declares
    :param precision: The session precision (`mixed`, `fp16`, or `fp32`)
    :param backend: The requested backend (`auto`, `cuda`, `hip`, or `vulkan`)
    :return: A fresh mapping; empty for a family/backend that needs none
    """
    if family is None:
        return {}
    normalized = precision.strip().lower()
    active = _resolve_active_backend(backend, family, normalized)
    if active == "cuda":
        if (family, normalized) in _PRECISION_CUDA_KERNEL_OPTIONS:
            return dict(_PRECISION_CUDA_KERNEL_OPTIONS[family, normalized])
        return dict(_RECOMMENDED_CUDA_KERNEL_OPTIONS.get(family, {}))
    if active == "vulkan":
        return dict(_RECOMMENDED_VULKAN_KERNEL_OPTIONS)
    return {}


def build_kernel_options(
    family: str | None,
    overrides: Mapping[str, int] | None = None,
    *,
    precision: str = "fp16",
    backend: PgrtBackend = "auto",
) -> dict[str, int]:
    """
    Start from the family's recommended switches and let explicit ones win.

    Unknown names and out-of-range values are the runtime's call: it rejects them when the
    session opens, so the table here cannot drift away from the native one.

    :param family: The `family_name` a package declares
    :param overrides: The switches the user asked for
    :param precision: The session precision (`mixed`, `fp16`, or `fp32`)
    :param backend: The requested backend (`auto`, `cuda`, `hip`, or `vulkan`)
    :return: The kernel options to open the session with
    """
    options = recommended_kernel_options(family, precision, backend=backend)
    if overrides:
        options.update(overrides)
    return options


def parse_kernel_options(values: Iterable[str]) -> dict[str, int]:
    """
    Parse `name=value` kernel switches from the command line.

    :param values: The raw `--kernel-option` values
    :return: The switches, keyed by name
    :raises ValueError: If a value is not `name=<integer>`
    """
    options: dict[str, int] = {}
    for value in values:
        name, separator, raw = value.partition("=")
        name = name.strip()
        if not separator or not name or not raw.strip():
            raise ValueError(f"Kernel option {value!r} is not `name=value`.")
        try:
            options[name] = int(raw.strip())
        except ValueError:
            raise ValueError(f"Kernel option {name!r} needs an integer value, got {raw.strip()!r}.") from None
    return options


def resolve_precision(
    family: str | None,
    precision: str,
    *,
    backend: PgrtBackend = "auto",
) -> PgrtPrecision:
    """
    Check a requested precision against the family and backend that have to run it.

    :param family: The `family_name` a package declares
    :param precision: The requested precision, case insensitive
    :param backend: The requested backend (`auto`, `cuda`, `hip`, or `vulkan`)
    :return: The normalized precision
    :raises ValueError: If the precision is unknown, or unsupported on CUDA
    """
    normalized = precision.strip().lower()
    if normalized not in PGRT_PRECISIONS:
        raise ValueError(f"Unknown precision {precision!r}, expected one of: {', '.join(PGRT_PRECISIONS)}.")
    if normalized == "fp32" and backend == "cuda" and family in _CUDA_NO_FP32_FAMILIES:
        raise ValueError(
            f"The fp32 path on CUDA is not available for {family} models. "
            "Use `--precision mixed`, `--precision fp16`, or switch to `--backend vulkan` / `--backend hip`."
        )
    return normalized


def _macos_vulkan_library_dirs() -> list[Path]:
    """Candidate directories holding `libvulkan.dylib` on macOS, where dlopen skips Homebrew/SDK paths."""
    if sys.platform != "darwin":
        return []
    candidates: list[Path] = []
    vulkan_sdk = os.environ.get("VULKAN_SDK")
    if vulkan_sdk:
        candidates.append(Path(vulkan_sdk) / "lib")
    # Prefer the Vulkan SDK loader before Homebrew so MoltenVK is loaded once without duplicates.
    candidates.extend((Path("/usr/local/lib"), Path("/opt/homebrew/lib")))
    return [path for path in candidates if (path / "libvulkan.dylib").is_file()]


def _macos_vulkan_icd_dirs() -> list[Path]:
    """Standard macOS directories where Vulkan ICD JSON manifests live."""
    if sys.platform != "darwin":
        return []
    candidates: list[Path] = []
    vulkan_sdk = os.environ.get("VULKAN_SDK")
    if vulkan_sdk:
        candidates.append(Path(vulkan_sdk) / "share" / "vulkan" / "icd.d")
    candidates.extend((
        Path("/usr/local/share/vulkan/icd.d"),
        Path("/usr/local/etc/vulkan/icd.d"),
        Path("/opt/homebrew/etc/vulkan/icd.d"),
        Path("/opt/homebrew/share/vulkan/icd.d"),
    ))
    return [path for path in candidates if path.is_dir()]


def _dedupe_macos_vulkan_icds(icd_dirs: Sequence[Path] | None = None) -> str | None:
    """
    Set `VK_DRIVER_FILES` when multiple macOS ICD manifests point at the same driver dylib.

    Homebrew's `vulkan-loader` scans both `/opt/homebrew` and `/usr/local`, loading two copies of
    `libMoltenVK.dylib` into one process (`objc: Class MVKBlockObserver is implemented in both`).
    """
    if sys.platform != "darwin":
        return None
    if any(os.environ.get(var) for var in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES")):
        return None

    selected: list[Path] = []
    seen_libs: set[str] = set()
    had_duplicate = False
    for directory in icd_dirs if icd_dirs is not None else _macos_vulkan_icd_dirs():
        for manifest in sorted(directory.glob("*.json")):
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            icd = data.get("ICD") if isinstance(data, dict) else None
            lib_raw = icd.get("library_path") if isinstance(icd, dict) else None
            if not isinstance(lib_raw, str) or not lib_raw:
                continue
            lib_name = Path(lib_raw).name
            if lib_name in seen_libs:
                had_duplicate = True
                continue
            seen_libs.add(lib_name)
            selected.append(manifest)

    if not had_duplicate or not selected:
        return None
    joined = ":".join(str(path) for path in selected)
    os.environ["VK_DRIVER_FILES"] = joined
    return joined


def resolve_pgrt_library_dirs(dll_dirs: Sequence[str | Path] = ()) -> list[Path]:
    """
    Combine explicit library directories with macOS Vulkan loader search paths.

    Windows and Linux drivers install the Vulkan loader onto standard OS library paths; macOS does
    not, so Python processes need `$VULKAN_SDK/lib`, `/usr/local/lib`, and `/opt/homebrew/lib` passed
    to `pemulih_gambar.preload_dll_libraries`.

    :param dll_dirs: User-supplied directories to check first
    :return: Deduplicated list of directories to pass to the runtime preloader
    """
    dirs: list[Path] = []
    seen: set[Path] = set()
    for candidate in dll_dirs:
        path = Path(candidate).expanduser()
        if path not in seen:
            seen.add(path)
            dirs.append(path)
    for fallback in _macos_vulkan_library_dirs():
        if fallback not in seen:
            seen.add(fallback)
            dirs.append(fallback)
    return dirs


def preload_pgrt_libraries(dll_dirs: Sequence[str | Path] = ()) -> dict[str, str | None]:
    """
    Preload native GPU libraries for the active platform, including the macOS Vulkan loader.

    :param dll_dirs: Extra directories to search before platform defaults
    :return: Map of library filename to load error message (`None` on success)
    """
    pgrt = get_pgrt()
    preload = getattr(pgrt, "preload_dll_libraries", None)
    if not callable(preload):
        return {}
    resolved = resolve_pgrt_library_dirs(dll_dirs)
    loader_dir = next((path for path in resolved if (path / "libvulkan.dylib").is_file()), None)
    if sys.platform == "darwin" and (loader_dir is None or str(loader_dir).startswith("/opt/homebrew")):
        _dedupe_macos_vulkan_icds()
    return dict(preload(paths=[str(path) for path in resolved] if resolved else None))


def _load_torch_cuda_libraries() -> None:
    """Import torch first, so the cuBLASLt and cuDNN its CUDA build loaded are in the process."""
    try:
        from ..lazy import get_torch
    except ImportError:
        return
    try:
        get_torch()
    except ImportError:
        # Without torch the native loader has to find the CUDA libraries on its own.
        pass


def create_pgrt_session(
    model_path: str | Path,
    *,
    family: str | None,
    backend: PgrtBackend = "auto",
    device_id: int = 0,
    precision: str = "fp16",
    cache_dir: str | Path | None = None,
    enable_cuda_graph: bool = True,
    dll_dirs: Sequence[str | Path] = (),
    kernel_options: Mapping[str, int] | None = None,
) -> PgrtSession:
    """
    Open a native session for a package, with the kernel switches its family and backend recommend.

    :param model_path: The `.ummodel` package to open
    :param family: The `family_name` :func:`read_ummodel` reported
    :param backend: The GPU backend (`auto`, `cuda`, `hip`, or `vulkan`)
    :param device_id: The device index in the selected backend
    :param precision: `mixed`, `fp16` or `fp32`, as :func:`resolve_precision` accepts it
    :param cache_dir: Where to keep the tuned plan / shader pipeline cache files, `None` disables it
    :param enable_cuda_graph: Capture the forward pass into a CUDA graph (CUDA only)
    :param dll_dirs: Extra library search directories for CUDA/HIP DLLs
    :param kernel_options: Explicit switches that override the recommended ones
    :return: The open `pemulih_gambar.InferenceSession`
    :raises ImportError: If `pemulih_gambar` is not installed
    :raises ValueError: If the precision cannot be used, or the runtime rejects an option
    """
    pgrt = get_pgrt()
    preload_pgrt_libraries(dll_dirs)
    if backend in ("auto", "cuda"):
        providers = getattr(pgrt, "get_providers", None)
        if not callable(providers) or "cuda" in providers():
            _load_torch_cuda_libraries()

    normalized_precision = resolve_precision(family, precision, backend=backend)
    options = pgrt.SessionOptions(
        precision=normalized_precision,
        device_id=device_id,
        cache_dir=None if cache_dir is None else Path(cache_dir),
        enable_cuda_graph=enable_cuda_graph,
        dll_dirs=[Path(d) for d in dll_dirs],
        kernel_options=build_kernel_options(family, kernel_options, precision=normalized_precision, backend=backend),
        backend=backend,
    )
    return cast("PgrtSession", pgrt.InferenceSession(Path(model_path).expanduser(), options))


def session_uses_fp32_inputs(
    session: PgrtSession | PgrtSessionPool,
    *,
    precision: PgrtPrecision,
) -> bool:
    """
    Determine whether `session.run()` expects FP32 inputs.

    Vulkan sessions take FP32 NumPy arrays even when ``precision="fp16"``. Checking the
    session's own input tensor metadata handles every backend uniformly.

    :param session: An open session or session pool
    :param precision: The session's configured precision
    :return: ``True`` when the session expects float32 tensors, ``False`` for float16
    """
    inputs = session.get_inputs()
    if inputs:
        tensor_type = getattr(inputs[0], "type", None)
        if tensor_type == "tensor(float16)":
            return False
        if tensor_type in ("tensor(float)", "tensor(float32)"):
            return True
    return precision != "fp16"


def pgrt_tiling_constraints(package: PgrtPackageInfo) -> tuple[int, int]:
    """
    Return the ``(alignment, min_tile_size)`` spatial constraints a package requires.

    :param package: The inspected `.ummodel` metadata
    :return: ``(alignment, min_tile_size)`` in input pixels
    """
    alignment = package.alignment if package.alignment and package.alignment > 0 else 1
    if isinstance(package.details, FdatDetails) and package.details.unshuffle > 1:
        min_tile = package.details.unshuffle
    else:
        min_tile = _MIN_TILE_SIZES.get(package.family or "", 1)
    return alignment, min_tile


def fit_native_tile_size(
    session: PgrtSession | PgrtSessionPool,
    height: int,
    width: int,
    *,
    tile_size: int,
    batch_size: int,
    tile_overlap: int,
    tiling: PgrtTiling,
    overlap_method: PgrtOverlapMethod,
) -> int:
    """
    Ask the runtime for the largest tile cap that still fits the free VRAM.

    :param session: The open native session or pool
    :param height: The page height in pixels
    :param width: The page width in pixels
    :param tile_size: The cap to keep when a larger tile would not fit
    :param batch_size: How many tiles one inference call runs
    :param tile_overlap: Total overlap between two neighbouring tiles
    :param tiling: The page layout the run will use
    :param overlap_method: The blend the run will use
    :return: The tile cap to run the page with
    """
    fit = getattr(session, "fit_tile_size", None)
    if fit is None:
        return tile_size
    return int(
        fit(
            height,
            width,
            default_tile=tile_size,
            batch_size=batch_size,
            overlap=tile_overlap,
            tiling=tiling,
            overlap_method=overlap_method,
        )
    )


def run_pgrt_tiled_image(
    image: Any,
    session: PgrtSession,
    *,
    batch_size: int,
    tile_size: int,
    tile_overlap: int,
    tiling: PgrtTiling,
    background: Literal["white", "black"],
    contrast_stretch: bool,
    overlap_method: PgrtOverlapMethod = "centered",
) -> Any:
    """Run native GPU tiling and retain the input image's alpha and output mode."""
    import gambaran

    from ..lazy import get_numpy

    np = get_numpy()
    alpha = image.channel("A") if image.hasalpha() else None

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if contrast_stretch:
        low = int(rgb.min())
        high = int(rgb.max())
        if high > low:
            rgb = np.rint((rgb.astype(np.float32) - low) * (255.0 / (high - low))).astype(np.uint8)
    rgb = np.ascontiguousarray(rgb)
    output = session.run_tiled(
        rgb,
        tile_size=tile_size,
        batch_size=batch_size,
        overlap=tile_overlap,
        tiling=tiling,
        overlap_method=overlap_method,
        background=background,
    )
    result = gambaran.from_array(output, "RGB")

    if alpha is not None:
        resized_alpha = alpha.resize(result.size, kernel="bicubic")
        if image.mode == "LA":
            result = gambaran.from_array(np.dstack([np.asarray(result.convert("L")), np.asarray(resized_alpha)]), "LA")
        else:
            result = gambaran.from_array(np.dstack([output, np.asarray(resized_alpha)]), "RGBA")
    elif image.mode == "P":
        result = result.quantize(palette=image, dither=None)
    elif image.mode not in ("RGB", "RGBA"):
        result = result.convert(image.mode)
    return result


def _is_oom_error(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or (isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower())


class PgrtSessionPool:
    """
    Keep up to `max_sessions` prepared `InferenceSession` instances keyed by batch shape.

    Each native session holds one prepared ``(N, C, H, W)`` shape at a time, so variable edge
    tiling across a page would otherwise re-prepare and re-capture CUDA Graphs repeatedly.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        family: str | None,
        backend: PgrtBackend = "auto",
        device_id: int = 0,
        precision: str = "fp16",
        cache_dir: str | Path | None = None,
        enable_cuda_graph: bool = True,
        dll_dirs: Sequence[str | Path] = (),
        kernel_options: Mapping[str, int] | None = None,
        max_sessions: int = 4,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1.")
        self._model_path = model_path
        self._family = family
        self._backend: PgrtBackend = backend
        self._device_id = device_id
        self._precision = precision
        self._cache_dir = cache_dir
        self._enable_cuda_graph = enable_cuda_graph
        self._dll_dirs = list(dll_dirs)
        self._kernel_options = dict(kernel_options) if kernel_options is not None else None
        self._max_sessions = max_sessions
        self._closed = False

        primary = self._open_session()
        self._primary = primary
        self.scale_factor: int = primary.scale_factor
        self.context: int = primary.context
        self._inputs = primary.get_inputs()
        self._outputs = primary.get_outputs()
        self._sessions: OrderedDict[tuple[int, int, int] | None, PgrtSession] = OrderedDict([(None, primary)])

    def _open_session(self) -> PgrtSession:
        return create_pgrt_session(
            self._model_path,
            family=self._family,
            backend=self._backend,
            device_id=self._device_id,
            precision=self._precision,
            cache_dir=self._cache_dir,
            enable_cuda_graph=self._enable_cuda_graph,
            dll_dirs=self._dll_dirs,
            kernel_options=self._kernel_options,
        )

    @property
    def session_count(self) -> int:
        """Number of open native sessions currently held in the pool."""
        return len(self._sessions)

    def get_backend(self) -> str:
        """Return the backend the pooled sessions opened with."""
        for session in self._sessions.values():
            getter = getattr(session, "get_backend", None)
            if callable(getter):
                return getter()
        return self._backend

    def get_session_info(self) -> dict[str, Any]:
        """Return diagnostics from the first open session in the pool."""
        for session in self._sessions.values():
            getter = getattr(session, "get_session_info", None)
            if callable(getter):
                return dict(getter())
        return {}

    def get_inputs(self) -> list[Any]:
        return list(self._inputs)

    def get_outputs(self) -> list[Any]:
        return list(self._outputs)

    def fit_tile_size(
        self,
        height: int,
        width: int,
        *,
        default_tile: int,
        batch_size: int = 1,
        overlap: int = 0,
        tiling: PgrtTiling = "even",
        overlap_method: PgrtOverlapMethod = "centered",
    ) -> int:
        """Borrow the VRAM estimator of the first pooled session that has one."""
        if self._closed:
            raise RuntimeError("The pgrt session pool is closed.")
        for session in self._sessions.values():
            fit = getattr(session, "fit_tile_size", None)
            if fit is None:
                continue
            return int(
                fit(
                    height,
                    width,
                    default_tile=default_tile,
                    batch_size=batch_size,
                    overlap=overlap,
                    tiling=tiling,
                    overlap_method=overlap_method,
                )
            )
        return default_tile

    def _evict_oldest(self, *, keep: PgrtSession | None = None) -> bool:
        for key in list(self._sessions):
            candidate = self._sessions[key]
            if candidate is keep:
                continue
            self._sessions.pop(key)
            candidate.close()
            return True
        return False

    def run(self, output_names: Sequence[str] | None, input_feed: Mapping[str, Any]) -> list[Any]:
        if self._closed:
            raise RuntimeError("The pgrt session pool is closed.")
        input_name = self._inputs[0].name if self._inputs else next(iter(input_feed))
        sample = input_feed[input_name]
        shape_key = (int(sample.shape[0]), int(sample.shape[2]), int(sample.shape[3]))

        if shape_key in self._sessions:
            session = self._sessions[shape_key]
            self._sessions.move_to_end(shape_key)
            return session.run(output_names, input_feed)

        if None in self._sessions:
            session = self._sessions.pop(None)
            self._sessions[shape_key] = session
            return session.run(output_names, input_feed)

        if len(self._sessions) < self._max_sessions:
            try:
                session = self._open_session()
            except Exception as exc:
                if not _is_oom_error(exc) or not self._evict_oldest():
                    raise
                # Opening an extra session hit VRAM limits; fall back to reusing the LRU slot.
                _, session = self._sessions.popitem(last=False)
            try:
                result = session.run(output_names, input_feed)
            except Exception as exc:
                if not _is_oom_error(exc):
                    session.close()
                    raise
                # Free cached sessions and retry once on this session before giving up.
                while self._evict_oldest(keep=session):
                    pass
                self._sessions[shape_key] = session
                return session.run(output_names, input_feed)
            self._sessions[shape_key] = session
            return result

        _, session = self._sessions.popitem(last=False)
        self._sessions[shape_key] = session
        try:
            return session.run(output_names, input_feed)
        except Exception as exc:
            if not _is_oom_error(exc) or len(self._sessions) <= 1:
                raise
            while self._evict_oldest(keep=session):
                pass
            return session.run(output_names, input_feed)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        while self._sessions:
            _, session = self._sessions.popitem(last=False)
            session.close()

    def __enter__(self) -> PgrtSessionPool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def export_ummodel(
    checkpoint: str | Path,
    destination: str | Path,
    *,
    kernel: str | None = None,
) -> PgrtPackageInfo:
    """
    Pack a SafeTensors or PyTorch checkpoint into a `.ummodel` package.

    :param checkpoint: The `.safetensors`, `.pth`, `.pt`, or `.ckpt` state dictionary
    :param destination: Where to write the package (`.ummodel`)
    :param kernel: When given, fail unless the checkpoint detects as that family
    :return: The normalized description of the written package
    :raises ImportError: If `pemulih-gambar-rt>=0.2.1` is not installed
    :raises ValueError: If the checkpoint has no native packer or mismatches `kernel`
    """
    pgrt = get_pgrt()
    export_fn = getattr(pgrt, "export_model", None)
    if not callable(export_fn):
        raise ImportError(
            "pemulih-gambar-rt>=0.2.1 is required for `.ummodel` export. "
            "Upgrade it with `pip install -U pemulih-gambar-rt`."
        )
    info = export_fn(Path(checkpoint).expanduser(), Path(destination).expanduser(), kernel=kernel)
    return _normalize_package(info)
