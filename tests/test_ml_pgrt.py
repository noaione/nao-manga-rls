"""Tests for the pemulih-gambar-rt native runtime wrapper and its commands.

Nothing here needs `pemulih-gambar-rt`, a GPU device, or a model file: the runtime is a fake
module in `sys.modules`, so the checks stay about how nmanga inspects a package, selects a
backend, and opens a session.
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from click.testing import CliRunner

from nmanga.ml.pgrt import (
    Dat2Details,
    EsrganDetails,
    FdatDetails,
    FiGSRDetails,
    GateRV3Details,
    MoSRDetails,
    PgrtSessionPool,
    SMoSRDetails,
    SpanDetails,
    build_kernel_options,
    create_pgrt_session,
    describe_package,
    export_ummodel,
    fit_native_tile_size,
    get_pgrt,
    parse_kernel_options,
    preload_pgrt_libraries,
    read_ummodel,
    recommended_kernel_options,
    resolve_pgrt_library_dirs,
    resolve_precision,
    session_uses_fp32_inputs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PAGE_MODEL = Path("/models/page.ummodel")


class FakeSessionOptions:
    """Captures the keyword arguments the wrapper builds."""

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


class FakeSession:
    """Stands in for an open native session."""

    scale_factor = 1
    context = 0

    def __init__(self, model_path: Path, options: FakeSessionOptions) -> None:
        self.model_path = model_path
        self.options = options
        self.closed = False

    def get_inputs(self) -> list[SimpleNamespace]:
        backend = self.options.kwargs.get("backend", "auto")
        tensor_type = "tensor(float)" if backend == "vulkan" else "tensor(float16)"
        return [SimpleNamespace(name="input", shape=("batch", 3, "height", "width"), type=tensor_type)]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="output", shape=("batch", 3, "height", "width"), type="tensor(float16)")]

    def fit_tile_size(self, height: int, width: int, **options: object) -> int:
        return int(cast("int", options["default_tile"])) // 2

    def close(self) -> None:
        self.closed = True


def _payload(family: str | None) -> SimpleNamespace | None:
    """Build the family payload `pemulih_gambar.peek_model` attaches."""
    if family == "gaterv3":
        return SimpleNamespace(
            scale=1,
            input_channels=3,
            output_channels=3,
            alignment=16,
            base_channels=32,
            tensors=12,
            operations=9,
            weight_bytes=1024,
            op_kinds={"Conv": 4, "Silu": 5},
            checkpoint="1x_umzi_digital_decompress_gaterv3_1.pth",
        )
    if family == "gaterv2":
        return SimpleNamespace(
            scale=1,
            input_channels=3,
            output_channels=3,
            alignment=16,
            base_channels=32,
            encoder_depths=(1, 1),
            decoder_depths=(1, 2),
            latent_blocks=2,
            attention_eps=0.00001,
            parameters=1000,
            weight_bytes=4000,
            checkpoint="gaterv2.pth",
        )
    if family == "moesr":
        return SimpleNamespace(
            scale=4,
            input_channels=3,
            output_channels=3,
            alignment=8,
            base_channels=64,
            groups=3,
            full_blocks=3,
            reduced_blocks=1,
            full_hidden=96,
            reduced_hidden=64,
            weight_bytes=5000,
            checkpoint="moesr.pth",
        )
    if family == "gfisrv2":
        return SimpleNamespace(
            scale=4,
            input_channels=3,
            output_channels=3,
            base_channels=48,
            blocks=24,
            hidden_channels=128,
            fourier_channels=30,
            weight_bytes=6000,
            checkpoint="gfisrv2.pth",
        )
    if family == "smosr":
        return SimpleNamespace(
            scale=2,
            input_channels=3,
            output_channels=3,
            reflection_padding=2,
            base_channels=48,
            first_blocks=2,
            middle_blocks=3,
            end_blocks=1,
            weight_bytes=7000,
            checkpoint="smosr.safetensors",
        )
    if family == "figsr":
        return SimpleNamespace(
            scale=2,
            input_channels=3,
            output_channels=3,
            reflection_padding=4,
            alignment=2,
            base_channels=32,
            blocks_per_group=12,
            hidden_channels=80,
            fourier_channels=8,
            square_kernel=13,
            band_kernel=17,
            weight_bytes=8000,
            checkpoint="figsr.safetensors",
        )
    if family == "mosr":
        return SimpleNamespace(
            scale=4,
            input_channels=3,
            output_channels=3,
            alignment=4,
            base_channels=64,
            blocks=6,
            dim=64,
            hidden=128,
            kernel_size=3,
            upsampler="dys",
            dysample_groups=4,
            weight_bytes=9000,
            checkpoint="mosr.safetensors",
        )
    if family == "esrgan":
        return SimpleNamespace(
            scale=4,
            input_channels=3,
            output_channels=3,
            shuffle_factor=1,
            num_blocks=23,
            num_filters=64,
            growth_channels=32,
            upsample_stages=2,
            flags=0,
            weight_bytes=16000,
            checkpoint="esrgan.pth",
        )
    if family == "dat2":
        return SimpleNamespace(
            scale=4,
            input_channels=3,
            output_channels=3,
            alignment=8,
            embed_dim=180,
            residual_groups=6,
            depth=6,
            heads=6,
            split_h=8,
            split_w=32,
            hidden_channels=128,
            feature_channels=64,
            weight_bytes=12000,
            checkpoint="dat2.pth",
        )
    if family == "span":
        return SimpleNamespace(
            scale=2,
            input_channels=3,
            output_channels=3,
            base_channels=48,
            blocks=6,
            weight_bytes=5000,
            checkpoint="span.safetensors",
        )
    if family == "fdat":
        return SimpleNamespace(
            scale=4,
            input_channels=3,
            output_channels=3,
            alignment=8,
            unshuffle=2,
            embed_dim=108,
            heads=4,
            groups=3,
            depth=2,
            ffn_dim=216,
            aim_dim=108,
            weight_bytes=9500,
            checkpoint="fdat.safetensors",
        )
    return None


def _fake_info(*, family: str | None, problems: tuple[str, ...] = ()) -> SimpleNamespace:
    """Build what `pemulih_gambar.peek_model` returns for that family."""
    sections = (
        SimpleNamespace(id=1, name="architecture", offset=0, length=64),
        SimpleNamespace(id=3, name="weights", offset=64, length=1984),
    )
    return SimpleNamespace(
        path=PAGE_MODEL,
        size=2048,
        version=1,
        family=1,
        family_name=family,
        schema=1,
        digest="abc123",
        sections=sections,
        payload=_payload(family),
        problems=problems,
    )


def _install_fake_runtime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    info: SimpleNamespace | None = None,
    providers: list[str] | None = None,
    compiled: list[str] | None = None,
) -> SimpleNamespace:
    """Put a fake `pemulih_gambar` in `sys.modules` and reset the import cache."""
    installed = info if info is not None else _fake_info(family="gaterv3")
    avail = ["cuda", "vulkan"] if providers is None else providers
    comp = ["cuda", "hip", "vulkan"] if compiled is None else compiled

    module = types.ModuleType("pemulih_gambar")
    module.__version__ = "0.2.0"  # type: ignore[attr-defined]
    module.peek_model = lambda path: installed  # type: ignore[attr-defined]
    module.SessionOptions = FakeSessionOptions  # type: ignore[attr-defined]
    module.InferenceSession = FakeSession  # type: ignore[attr-defined]
    module.preload_dll_libraries = lambda paths=None: {"cublas64_13.dll": None}  # type: ignore[attr-defined]
    module.get_providers = lambda: list(comp)  # type: ignore[attr-defined]
    module.available_providers = lambda: list(avail)  # type: ignore[attr-defined]
    module.provider_preference = lambda: "cuda" if "cuda" in avail else (avail[0] if avail else None)  # type: ignore[attr-defined]
    module.vulkan_devices = lambda: [  # type: ignore[attr-defined]
        {
            "index": 0,
            "device_name": "Fake GPU",
            "driver_name": "FakeDriver",
            "driver_info": "1.0",
            "api_version": (1 << 22) | (3 << 12) | 0,
            "device_type": 2,
            "subgroup_size": 32,
            "cooperative_matrix": True,
            "shader_float16": True,
            "storage_buffer16": True,
        }
    ]
    module.hip_devices = lambda: []  # type: ignore[attr-defined]
    module.set_dll_dir = lambda path: None  # type: ignore[attr-defined]
    module.export_model = lambda checkpoint, output, kernel=None: installed  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pemulih_gambar", module)
    get_pgrt.cache_clear()
    return installed


@pytest.fixture(autouse=True)
def _reset_runtime_cache():
    """Keep one test's fake runtime from leaking into the next one."""
    get_pgrt.cache_clear()
    yield
    get_pgrt.cache_clear()


def test_importing_the_module_stays_lightweight():
    script = "import sys, nmanga.ml.pgrt, nmanga.cli.pgrt; print('pemulih_gambar' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(REPO_ROOT),
    )

    assert result.stdout.strip() == "False"


def test_a_missing_runtime_names_the_extra_to_install(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "pemulih_gambar", None)
    get_pgrt.cache_clear()

    with pytest.raises(ImportError, match=r"nmanga\[denoiser\]"):
        read_ummodel("/models/page.ummodel")


# --------------------------------------------------------------------------------------
# Kernel options
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("family", "precision", "switches"),
    [
        ("gaterv3", "fp16", {"fuse_gate_pool": 1, "tune_projections": 1, "fuse_silu": 1, "fp16_conv_accum": 1}),
        ("gaterv3", "mixed", {"fuse_gate_pool": 1, "tune_projections": 1, "fuse_silu": 1, "fp16_conv_accum": 1}),
        ("gaterv2", "fp16", {"tune_plans": 1}),
        ("moesr", "fp16", {"fused_gate": 1}),
        ("gfisrv2", "fp16", {"fused_conv": 1}),
        ("smosr", "fp16", {"tune_convolutions": 1, "fuse_silu": 1}),
        ("smosr", "mixed", {"tune_convolutions": 1, "fuse_silu": 1}),
        ("smosr", "fp32", {}),
        ("figsr", "fp16", {"tune_convolutions": 1, "fuse_expand_gate": 1, "fuse_spatial_branch": 1}),
        (
            "figsr",
            "mixed",
            {"tune_convolutions": 1, "fuse_row_gate": 1, "fuse_expand_gate": 1, "fuse_spatial_branch": 1},
        ),
        ("figsr", "fp32", {"tune_convolutions": 1, "fp32_nchw": 1}),
        ("mosr", "fp16", {"fused_gate": 1, "dw_fp16": 1}),
        ("mosr", "mixed", {"fused_gate": 1}),
        ("mosr", "fp32", {}),
        ("gfisrv2", "fp32", {"fused_conv": 1}),
        ("esrgan", "fp16", {}),
        ("dat2", "fp16", {}),
        ("span", "fp16", {}),
        ("fdat", "fp16", {}),
    ],
)
def test_each_family_pins_its_recommended_switches_for_cuda(family: str, precision: str, switches: dict[str, int]):
    assert recommended_kernel_options(family, precision, backend="cuda") == switches


def test_hip_backend_adds_no_kernel_options():
    assert recommended_kernel_options("gaterv3", "fp16", backend="hip") == {}


def test_vulkan_backend_enables_recommended_vulkan_options():
    assert recommended_kernel_options("gaterv3", "fp16", backend="vulkan") == {
        "cooperative_matrix": 1,
        "coopmat_halo": 1,
        "fp16_accumulation": 1,
    }


def test_auto_backend_uses_vulkan_options_when_cuda_is_unavailable(monkeypatch: pytest.MonkeyPatch):
    _install_fake_runtime(monkeypatch, providers=["vulkan"])
    assert recommended_kernel_options("gaterv3", "fp16", backend="auto") == {
        "cooperative_matrix": 1,
        "coopmat_halo": 1,
        "fp16_accumulation": 1,
    }


def test_recommended_switches_default_to_fp16():
    assert recommended_kernel_options("smosr", backend="cuda") == {"tune_convolutions": 1, "fuse_silu": 1}
    assert recommended_kernel_options("figsr", backend="cuda") == {
        "tune_convolutions": 1,
        "fuse_expand_gate": 1,
        "fuse_spatial_branch": 1,
    }
    assert recommended_kernel_options("mosr", backend="cuda") == {"fused_gate": 1, "dw_fp16": 1}


def test_an_unknown_family_adds_no_switches():
    assert recommended_kernel_options(None, backend="cuda") == {}


def test_an_explicit_switch_overrides_a_recommended_one():
    options = build_kernel_options("gaterv3", {"fuse_gate_pool": 0}, backend="cuda")

    assert options == {"fuse_gate_pool": 0, "tune_projections": 1, "fuse_silu": 1, "fp16_conv_accum": 1}


def test_precision_scoped_overrides_merge_with_that_precisions_recommendations():
    assert build_kernel_options("figsr", {"fuse_row_gate": 0}, precision="mixed", backend="cuda") == {
        "tune_convolutions": 1,
        "fuse_row_gate": 0,
        "fuse_expand_gate": 1,
        "fuse_spatial_branch": 1,
    }


def test_kernel_options_parse_name_value_pairs():
    assert parse_kernel_options(["fuse_gate_pool=1", "workspace_mib = 256"]) == {
        "fuse_gate_pool": 1,
        "workspace_mib": 256,
    }


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("fuse_gate_pool", "is not `name=value`"),
        ("=1", "is not `name=value`"),
        ("fuse_gate_pool=", "is not `name=value`"),
        ("fuse_gate_pool=on", "needs an integer value"),
    ],
)
def test_a_malformed_kernel_option_is_rejected(value: str, message: str):
    with pytest.raises(ValueError, match=message):
        parse_kernel_options([value])


# --------------------------------------------------------------------------------------
# Precision
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["gaterv2", "moesr"])
def test_cuda_refuses_fp32_for_gaterv2_and_moesr(family: str):
    with pytest.raises(ValueError, match="not available"):
        resolve_precision(family, "fp32", backend="cuda")


@pytest.mark.parametrize("family", ["gaterv2", "moesr"])
@pytest.mark.parametrize("backend", ["vulkan", "hip", "auto"])
def test_vulkan_hip_and_auto_allow_fp32_on_gaterv2_and_moesr(family: str, backend: str):
    assert resolve_precision(family, "fp32", backend=backend) == "fp32"  # type: ignore[arg-type]


@pytest.mark.parametrize("family", ["gfisrv2", "smosr", "figsr", "mosr", "gaterv3", "esrgan", "dat2", "span", "fdat"])
def test_fp32_capable_families_accept_fp32(family: str):
    assert resolve_precision(family, "FP32", backend="cuda") == "fp32"


def test_an_unknown_precision_is_rejected():
    with pytest.raises(ValueError, match="Unknown precision"):
        resolve_precision("gaterv3", "bf16")


# --------------------------------------------------------------------------------------
# Package inspection
# --------------------------------------------------------------------------------------


def test_reading_a_package_normalizes_the_runtime_dataclasses(monkeypatch: pytest.MonkeyPatch):
    _install_fake_runtime(monkeypatch)

    info = read_ummodel("/models/page.ummodel")

    assert (info.family, info.schema, info.version, info.family_id) == ("gaterv3", 1, 1, 1)
    assert (info.scale, info.in_channels, info.out_channels) == (1, 3, 3)
    assert (info.alignment, info.base_channels) == (16, 32)
    assert [(section.id, section.name, section.length) for section in info.sections] == [
        (1, "architecture", 64),
        (3, "weights", 1984),
    ]
    assert info.details == GateRV3Details(
        tensors=12,
        operations=9,
        weight_bytes=1024,
        op_kinds=(("Conv", 4), ("Silu", 5)),
    )
    assert info.checkpoint == "1x_umzi_digital_decompress_gaterv3_1.pth"
    assert info.supported


def test_an_unsupported_package_reports_why(monkeypatch: pytest.MonkeyPatch):
    info = _fake_info(family=None, problems=("unknown kernel family 9",))
    _install_fake_runtime(monkeypatch, info=info)

    package = read_ummodel("/models/other.ummodel")
    lines = describe_package(package)

    assert not package.supported
    assert "kernel family 1" in lines[0]
    assert "unsupported" in lines[0]
    assert lines[-1] == "  problem: unknown kernel family 9"


def test_a_gaterv3_report_covers_the_header_and_the_schedule(monkeypatch: pytest.MonkeyPatch):
    _install_fake_runtime(monkeypatch)

    lines = describe_package(read_ummodel("/models/page.ummodel"))

    assert lines[0] == f"{PAGE_MODEL}: gaterv3 schema 1, supported"
    assert lines[1] == "  2.00 KiB (2,048 bytes), sha256 abc123"
    assert lines[2] == "  section 1 architecture: 64 bytes"
    assert lines[3] == "  section 3 weights: 1.94 KiB (1,984 bytes)"
    assert lines[4] == "  3 -> 3 channels, x1 scale, 16-pixel padding, 32 base channels"
    assert lines[5] == "  12 tensors, 9 operations, 1.00 KiB (1,024 bytes) of weights"
    assert lines[6] == "  operations: Conv 4, Silu 5"
    assert lines[7] == "  checkpoint: 1x_umzi_digital_decompress_gaterv3_1.pth"


@pytest.mark.parametrize(
    ("family", "expected"),
    [
        (
            "gaterv2",
            [
                "  3 -> 3 channels, x1 scale, 16-pixel padding, 32 base channels",
                "  encoder (1, 1), decoder (1, 2), 2 latent attention blocks (eps 1e-05)",
                "  1000 FP32 parameters, 3.91 KiB (4,000 bytes) of weights",
            ],
        ),
        (
            "moesr",
            [
                "  3 -> 3 channels, x4 scale, 8-pixel padding, 64 base channels",
                "  3 groups of 3 full-resolution and 1 reduced-resolution blocks",
                "  full 96 and reduced 64 hidden channels, 4.88 KiB (5,000 bytes) of weights",
            ],
        ),
        (
            "gfisrv2",
            [
                "  3 -> 3 channels, x4 scale, 48 base channels",
                "  24 blocks, 128 hidden and 30 Fourier channels",
                "  5.86 KiB (6,000 bytes) of weights",
            ],
        ),
        (
            "smosr",
            [
                "  3 -> 3 channels, x2 scale, 48 base channels",
                "  2 + 3 + 1 blocks, 2-pixel reflection padding",
                "  6.84 KiB (7,000 bytes) of weights",
            ],
        ),
        (
            "figsr",
            [
                "  3 -> 3 channels, x2 scale, 2-pixel padding, 32 base channels",
                "  2 groups of 12 blocks, 80 hidden and 8 Fourier channels",
                "  13x13 and 1x17 spatial kernels, 4-pixel reflection padding",
                "  7.81 KiB (8,000 bytes) of weights",
            ],
        ),
        (
            "mosr",
            [
                "  3 -> 3 channels, x4 scale, 4-pixel padding, 64 base channels",
                "  6 blocks, 64 dim and 128 hidden channels, 3x3 depthwise kernels",
                "  dys upsampler using 4 DySample groups per axis, 8.79 KiB (9,000 bytes) of weights",
            ],
        ),
        (
            "esrgan",
            [
                "  3 -> 3 channels, x4 scale",
                "  23 RRDB blocks, 64 filters, 32 growth channels, 2 upsample stages",
                "  15.62 KiB (16,000 bytes) of weights",
            ],
        ),
        (
            "dat2",
            [
                "  3 -> 3 channels, x4 scale, 8-pixel padding",
                "  embed 180, 6 groups x 6 blocks, 6 heads, 8x32 split",
                "  128 hidden and 64 feature channels, 11.72 KiB (12,000 bytes) of weights",
            ],
        ),
        (
            "span",
            [
                "  3 -> 3 channels, x2 scale, 48 base channels",
                "  6 blocks, 4.88 KiB (5,000 bytes) of weights",
            ],
        ),
        (
            "fdat",
            [
                "  3 -> 3 channels, x4 scale, 8-pixel padding",
                "  x4 scale, 2x unshuffle",
                "  embed 108, 3 groups x 2 blocks, 4 heads, ffn 216, aim 108",
                "  9.28 KiB (9,500 bytes) of weights",
            ],
        ),
    ],
)
def test_every_family_reports_its_architecture(monkeypatch: pytest.MonkeyPatch, family: str, expected: list[str]):
    _install_fake_runtime(monkeypatch, info=_fake_info(family=family))

    lines = describe_package(read_ummodel("/models/page.ummodel"))

    assert lines[0].startswith(f"{PAGE_MODEL}: {family} schema 1, ")
    assert lines[4:-1] == expected


def test_newer_families_normalize_their_payload_details(monkeypatch: pytest.MonkeyPatch):
    _install_fake_runtime(monkeypatch, info=_fake_info(family="esrgan"))
    assert read_ummodel("/models/page.ummodel").details == EsrganDetails(
        shuffle_factor=1,
        num_blocks=23,
        num_filters=64,
        growth_channels=32,
        upsample_stages=2,
        flags=0,
        weight_bytes=16000,
    )

    _install_fake_runtime(monkeypatch, info=_fake_info(family="dat2"))
    assert read_ummodel("/models/page.ummodel").details == Dat2Details(
        embed_dim=180,
        residual_groups=6,
        depth=6,
        heads=6,
        split_h=8,
        split_w=32,
        hidden_channels=128,
        feature_channels=64,
        weight_bytes=12000,
    )

    _install_fake_runtime(monkeypatch, info=_fake_info(family="span"))
    assert read_ummodel("/models/page.ummodel").details == SpanDetails(blocks=6, weight_bytes=5000)

    _install_fake_runtime(monkeypatch, info=_fake_info(family="fdat"))
    assert read_ummodel("/models/page.ummodel").details == FdatDetails(
        unshuffle=2,
        embed_dim=108,
        heads=4,
        groups=3,
        depth=2,
        ffn_dim=216,
        aim_dim=108,
        weight_bytes=9500,
    )


def test_smosr_and_figsr_normalize_their_payload_details(monkeypatch: pytest.MonkeyPatch):
    _install_fake_runtime(monkeypatch, info=_fake_info(family="smosr"))
    smosr_info = read_ummodel("/models/page.ummodel")
    assert smosr_info.details == SMoSRDetails(
        reflection_padding=2,
        first_blocks=2,
        middle_blocks=3,
        end_blocks=1,
        weight_bytes=7000,
    )

    _install_fake_runtime(monkeypatch, info=_fake_info(family="figsr"))
    figsr_info = read_ummodel("/models/page.ummodel")
    assert figsr_info.details == FiGSRDetails(
        reflection_padding=4,
        blocks_per_group=12,
        hidden_channels=80,
        fourier_channels=8,
        square_kernel=13,
        band_kernel=17,
        weight_bytes=8000,
    )


def test_mosr_normalizes_its_payload_details(monkeypatch: pytest.MonkeyPatch):
    _install_fake_runtime(monkeypatch, info=_fake_info(family="mosr"))

    info = read_ummodel("/models/page.ummodel")

    assert info.details == MoSRDetails(
        blocks=6,
        dim=64,
        hidden=128,
        kernel_size=3,
        upsampler="dys",
        dysample_groups=4,
        weight_bytes=9000,
    )


def test_an_unreadable_payload_still_reports_the_container(monkeypatch: pytest.MonkeyPatch):
    """A known family with an unsupported payload schema has no payload to report."""
    info = _fake_info(family="gaterv3", problems=("Unsupported GateRV3 model payload version",))
    info.payload = None
    _install_fake_runtime(monkeypatch, info=info)

    lines = describe_package(read_ummodel("/models/page.ummodel"))

    assert lines[0] == f"{PAGE_MODEL}: gaterv3 schema 1, unsupported"
    assert lines[-1] == "  problem: Unsupported GateRV3 model payload version"


# --------------------------------------------------------------------------------------
# Session creation
# --------------------------------------------------------------------------------------


def _no_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nmanga.ml.pgrt._load_torch_cuda_libraries", lambda: None)


def test_a_session_opens_with_the_family_switches_and_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    _install_fake_runtime(monkeypatch)
    _no_torch(monkeypatch)
    cache_dir = tmp_path / "pgrt-cache"

    session = create_pgrt_session(
        "/models/page.ummodel",
        family="gaterv3",
        backend="cuda",
        device_id=1,
        precision="fp16",
        cache_dir=cache_dir,
        enable_cuda_graph=False,
        kernel_options={"fuse_gate_pool": 0},
    )

    assert isinstance(session, FakeSession)
    assert session.model_path == Path("/models/page.ummodel")
    assert session.options.kwargs == {
        "backend": "cuda",
        "precision": "fp16",
        "device_id": 1,
        "cache_dir": cache_dir,
        "enable_cuda_graph": False,
        "dll_dirs": [],
        "kernel_options": {
            "fuse_gate_pool": 0,
            "tune_projections": 1,
            "fuse_silu": 1,
            "fp16_conv_accum": 1,
        },
    }


def test_a_vulkan_session_reports_fp32_inputs_even_under_fp16(monkeypatch: pytest.MonkeyPatch):
    _install_fake_runtime(monkeypatch)
    _no_torch(monkeypatch)

    session = create_pgrt_session(
        "/models/page.ummodel",
        family="gaterv3",
        backend="vulkan",
        precision="fp16",
    )

    assert session.options.kwargs["backend"] == "vulkan"  # type: ignore[attr-defined]
    assert session.options.kwargs["kernel_options"] == {  # type: ignore[attr-defined]
        "cooperative_matrix": 1,
        "coopmat_halo": 1,
        "fp16_accumulation": 1,
    }
    assert session_uses_fp32_inputs(session, precision="fp16") is True


def test_macos_vulkan_loader_dirs_are_resolved_and_preloaded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from nmanga.ml.pgrt import _macos_vulkan_library_dirs

    sdk_lib = tmp_path / "sdk" / "lib"
    sdk_lib.mkdir(parents=True)
    (sdk_lib / "libvulkan.dylib").write_bytes(b"")
    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()

    monkeypatch.setattr("nmanga.ml.pgrt.sys.platform", "darwin")
    monkeypatch.setenv("VULKAN_SDK", str(tmp_path / "sdk"))
    assert sdk_lib in _macos_vulkan_library_dirs()

    resolved = resolve_pgrt_library_dirs([custom_dir, sdk_lib])
    assert resolved[:2] == [custom_dir, sdk_lib]

    seen_paths: list[list[str] | None] = []
    _install_fake_runtime(monkeypatch)
    monkeypatch.setattr(
        sys.modules["pemulih_gambar"],
        "preload_dll_libraries",
        lambda paths=None: seen_paths.append(paths) or {"libvulkan.dylib": None},
    )
    _no_torch(monkeypatch)

    create_pgrt_session("/models/page.ummodel", family="gaterv3", backend="vulkan", precision="fp16")
    assert seen_paths and str(sdk_lib) in (seen_paths[0] or [])


def test_macos_icd_deduplication_suppresses_duplicate_moltenvk(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import json

    from nmanga.ml.pgrt import _dedupe_macos_vulkan_icds

    icd_a = tmp_path / "local" / "icd.d"
    icd_b = tmp_path / "homebrew" / "icd.d"
    icd_a.mkdir(parents=True)
    icd_b.mkdir(parents=True)

    (icd_a / "MoltenVK_icd.json").write_text(json.dumps({"ICD": {"library_path": "../../../lib/libMoltenVK.dylib"}}))
    (icd_a / "libkosmickrisp_icd.json").write_text(
        json.dumps({"ICD": {"library_path": "../../../lib/libvulkan_kosmickrisp.dylib"}})
    )
    (icd_b / "MoltenVK_icd.json").write_text(json.dumps({"ICD": {"library_path": "../../../lib/libMoltenVK.dylib"}}))

    monkeypatch.setattr("nmanga.ml.pgrt.sys.platform", "darwin")
    monkeypatch.delenv("VK_DRIVER_FILES", raising=False)
    monkeypatch.delenv("VK_ICD_FILENAMES", raising=False)
    monkeypatch.delenv("VK_ADD_DRIVER_FILES", raising=False)

    joined = _dedupe_macos_vulkan_icds([icd_a, icd_b])
    assert joined is not None
    parts = joined.split(":")
    assert parts == [str(icd_a / "MoltenVK_icd.json"), str(icd_a / "libkosmickrisp_icd.json")]


def test_non_macos_library_dirs_stay_explicit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("nmanga.ml.pgrt.sys.platform", "linux")
    assert resolve_pgrt_library_dirs() == []
    _install_fake_runtime(monkeypatch)
    seen_paths: list[list[str] | None] = []
    monkeypatch.setattr(
        sys.modules["pemulih_gambar"],
        "preload_dll_libraries",
        lambda paths=None: seen_paths.append(paths) or {},
    )
    preload_pgrt_libraries()
    assert seen_paths == [None]


def test_a_session_can_disable_the_plan_cache(monkeypatch: pytest.MonkeyPatch):
    _install_fake_runtime(monkeypatch)
    _no_torch(monkeypatch)

    session = create_pgrt_session("/models/page.ummodel", family="moesr", backend="cuda", cache_dir=None)

    assert session.options.kwargs["cache_dir"] is None  # type: ignore[attr-defined]
    assert session.options.kwargs["kernel_options"] == {"fused_gate": 1}  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("family", "precision", "expected_options"),
    [
        ("smosr", "fp16", {"tune_convolutions": 1, "fuse_silu": 1}),
        ("smosr", "mixed", {"tune_convolutions": 1, "fuse_silu": 1}),
        ("smosr", "fp32", {}),
        ("figsr", "fp16", {"tune_convolutions": 1, "fuse_expand_gate": 1, "fuse_spatial_branch": 1}),
        (
            "figsr",
            "mixed",
            {"tune_convolutions": 1, "fuse_row_gate": 1, "fuse_expand_gate": 1, "fuse_spatial_branch": 1},
        ),
        ("figsr", "fp32", {"tune_convolutions": 1, "fp32_nchw": 1}),
    ],
)
def test_a_session_picks_precision_scoped_recommended_options(
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    precision: str,
    expected_options: dict[str, int],
):
    _install_fake_runtime(monkeypatch, info=_fake_info(family=family))
    _no_torch(monkeypatch)

    session = create_pgrt_session("/models/page.ummodel", family=family, backend="cuda", precision=precision)

    assert session.options.kwargs["precision"] == precision  # type: ignore[attr-defined]
    assert session.options.kwargs["kernel_options"] == expected_options  # type: ignore[attr-defined]


# --------------------------------------------------------------------------------------
# VRAM fitting
# --------------------------------------------------------------------------------------


class _EstimatorSession:
    """Records what the runtime's VRAM estimator was asked, and answers a smaller cap."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def fit_tile_size(self, height: int, width: int, **options: object) -> int:
        self.calls.append({"height": height, "width": width, **options})
        return 768


def test_fitting_a_tile_size_asks_the_runtime_with_the_run_shape():
    session = _EstimatorSession()

    fitted = fit_native_tile_size(
        session,  # type: ignore[arg-type]
        2480,
        3508,
        tile_size=1024,
        batch_size=8,
        tile_overlap=64,
        tiling="fewest-even",
        overlap_method="linear",
    )

    assert fitted == 768
    assert session.calls == [
        {
            "height": 2480,
            "width": 3508,
            "default_tile": 1024,
            "batch_size": 8,
            "overlap": 64,
            "tiling": "fewest-even",
            "overlap_method": "linear",
        }
    ]


def test_fitting_a_tile_size_keeps_the_cap_on_a_runtime_without_an_estimator():
    class _OlderSession:
        pass

    fitted = fit_native_tile_size(
        _OlderSession(),  # type: ignore[arg-type]
        2480,
        3508,
        tile_size=1024,
        batch_size=8,
        tile_overlap=64,
        tiling="even",
        overlap_method="centered",
    )

    assert fitted == 1024


def test_the_session_pool_estimates_through_a_pooled_session(monkeypatch: pytest.MonkeyPatch):
    _install_fake_runtime(monkeypatch)
    _no_torch(monkeypatch)

    with PgrtSessionPool("/models/page.ummodel", family="mosr") as pool:
        fitted = fit_native_tile_size(
            pool,
            2480,
            3508,
            tile_size=1024,
            batch_size=8,
            tile_overlap=64,
            tiling="even",
            overlap_method="centered",
        )

    assert fitted == 512


# --------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------


def test_exporting_requires_runtime_with_export_model(monkeypatch: pytest.MonkeyPatch):
    _install_fake_runtime(monkeypatch)
    monkeypatch.delattr(sys.modules["pemulih_gambar"], "export_model")

    with pytest.raises(ImportError, match=r"pemulih-gambar-rt>=0\.2\.1"):
        export_ummodel("model.safetensors", "model.ummodel")


def test_exporting_returns_the_written_package(monkeypatch: pytest.MonkeyPatch):
    info = _fake_info(family="gaterv2")
    _install_fake_runtime(monkeypatch, info=info)
    captured: list[tuple[Path, Path, str | None]] = []

    def fake_export(checkpoint: Path, output: Path, kernel: str | None = None):
        captured.append((checkpoint, output, kernel))
        return info

    monkeypatch.setattr(sys.modules["pemulih_gambar"], "export_model", fake_export)

    package = export_ummodel("model.safetensors", "model.ummodel", kernel="gaterv2")

    assert captured == [(Path("model.safetensors"), Path("model.ummodel"), "gaterv2")]
    assert package.family == "gaterv2"
    assert package.path == Path("/models/page.ummodel")


def test_to_ummodel_cli_packs_checkpoint_into_output_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from nmanga.cli.pgrt import pgrt_group

    ckpt = tmp_path / "model.safetensors"
    ckpt.write_bytes(b"weights")
    out_dir = tmp_path / "out"

    info = _fake_info(family="span")
    _install_fake_runtime(monkeypatch, info=info)
    monkeypatch.setattr(sys.modules["pemulih_gambar"], "export_model", lambda c, o, kernel=None: info)

    result = CliRunner().invoke(pgrt_group, ["to-ummodel", str(ckpt), "-o", str(out_dir), "-k", "span"])

    assert result.exit_code == 0
    assert "Packing model.safetensors into model.ummodel" in result.output


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------


def test_backends_command_lists_providers_and_devices(monkeypatch: pytest.MonkeyPatch):
    from nmanga.cli.pgrt import pgrt_group

    _install_fake_runtime(monkeypatch)
    result = CliRunner().invoke(pgrt_group, ["backends"])

    assert result.exit_code == 0
    assert "CUDA" in result.output
    assert "Vulkan" in result.output
    assert "Fake GPU (FakeDriver 1.0)" in result.output
    assert "discrete, Vulkan 1.3.0, coopmat, fp16, subgroup 32" in result.output


def test_backends_raw_prints_preloaded_libraries(monkeypatch: pytest.MonkeyPatch):
    from nmanga.cli.pgrt import pgrt_group

    _install_fake_runtime(monkeypatch, providers=["vulkan"], compiled=["vulkan"])
    result = CliRunner().invoke(pgrt_group, ["backends", "--raw"])

    assert result.exit_code == 0
    assert "Preloaded libraries:" in result.output
    assert "cublas64_13.dll: ok" in result.output
    assert "Fake GPU" in result.output


def test_backends_raw_handles_probe_errors(monkeypatch: pytest.MonkeyPatch):
    from nmanga.cli.pgrt import pgrt_group

    _install_fake_runtime(monkeypatch, providers=[], compiled=["vulkan"])
    monkeypatch.setattr(
        sys.modules["pemulih_gambar"],
        "vulkan_devices",
        lambda: (_ for _ in ()).throw(RuntimeError("no vulkan")),
    )
    result = CliRunner().invoke(pgrt_group, ["backends", "--raw"])

    assert result.exit_code == 0
    assert "Vulkan device probe failed: no vulkan" in result.output


def test_umzi_alias_invokes_pgrt_group(monkeypatch: pytest.MonkeyPatch):
    from nmanga.cmd import main

    _install_fake_runtime(monkeypatch, providers=["vulkan"], compiled=["vulkan"])
    result = CliRunner().invoke(main, ["umzi", "backends"])

    assert result.exit_code == 0
    assert "Fake GPU" in result.output


def test_peek_fails_on_an_unsupported_package(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from nmanga.cli.pgrt import pgrt_group

    model = tmp_path / "page.ummodel"
    model.write_bytes(b"not a package")
    _install_fake_runtime(monkeypatch, info=_fake_info(family=None, problems=("unknown kernel family 9",)))

    peek = pgrt_group.commands["peek"].callback

    assert peek((model,)) == 1


def test_peek_accepts_a_folder_of_packages(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from nmanga.cli.pgrt import pgrt_group

    (tmp_path / "page.ummodel").write_bytes(b"package")
    _install_fake_runtime(monkeypatch)

    peek = pgrt_group.commands["peek"].callback

    assert peek((tmp_path,)) == 0


def test_infer_rejects_a_model_that_is_not_a_ummodel(tmp_path: Path):
    from nmanga.cli.pgrt import pgrt_group

    (tmp_path / "in").mkdir()
    model = tmp_path / "model.onnx"
    model.write_bytes(b"")
    out = tmp_path / "out"

    result = CliRunner().invoke(
        pgrt_group,
        ["infer", str(tmp_path / "in"), "-o", str(out), "-m", str(model)],
    )

    assert result.exit_code == 2
    assert "nmanga pgrt to-ummodel" in result.output


def test_infer_refuses_a_layout_or_flag_its_tiler_cannot_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from nmanga.cli.pgrt import pgrt_group

    (tmp_path / "in").mkdir()
    model = tmp_path / "page.ummodel"
    model.write_bytes(b"package")
    _install_fake_runtime(monkeypatch)
    common = ["infer", str(tmp_path / "in"), "-o", str(tmp_path / "out"), "-m", str(model)]

    default_layout = CliRunner().invoke(pgrt_group, [*common, "--tta"])
    fitted_tta = CliRunner().invoke(pgrt_group, [*common, "--tta", "-tm", "fixed", "--fit-vram"])

    assert default_layout.exit_code == 2
    assert "shared CPU tiler" in default_layout.output
    assert fitted_tta.exit_code == 2
    assert "does not use" in fitted_tta.output


# --------------------------------------------------------------------------------------
# The shared tiler
# --------------------------------------------------------------------------------------

DYNAMIC_SHAPE = ("batch", "channels", "height", "width")


class _IdentityTilerSession:
    """A x1 native session that returns its input and records the batch sizes it saw."""

    scale_factor = 1
    context = 0

    def __init__(self) -> None:
        self.batches: list[int] = []

    def get_inputs(self):
        return [SimpleNamespace(name="input", shape=DYNAMIC_SHAPE, type="tensor(float16)")]

    def get_outputs(self):
        return [SimpleNamespace(name="output", shape=DYNAMIC_SHAPE, type="tensor(float16)")]

    def run(self, names, feeds):
        sample = feeds["input"]
        assert sample.dtype == np.float16
        self.batches.append(len(sample))
        return [np.ascontiguousarray(sample)]


def test_the_shared_tiler_runs_a_native_session():
    """The ONNX tiler only needs the surface `pemulih_gambar.InferenceSession` offers."""
    import gambaran

    from nmanga.ml.onnx_backend import denoise_single_image_with_overlap

    page = gambaran.new("RGB", (96, 64), (10, 20, 30))
    result = denoise_single_image_with_overlap(
        page, _IdentityTilerSession(), batch_size=2, tile_size=32, tile_overlap=8
    )

    assert result.size == page.size
    assert result.tobytes() == page.tobytes()


def test_a_short_final_batch_is_padded_for_a_native_session():
    """The native session prepares one padded shape at a time, so a short last batch can be filled."""
    import gambaran

    from nmanga.ml.onnx_backend import denoise_single_image_with_overlap

    page = gambaran.new("RGB", (96, 64), (10, 20, 30))
    exact = _IdentityTilerSession()
    padded = _IdentityTilerSession()
    denoise_single_image_with_overlap(page, exact, batch_size=5, tile_size=32, tile_overlap=8)
    result = denoise_single_image_with_overlap(
        page, padded, batch_size=5, tile_size=32, tile_overlap=8, pad_final_batch=True
    )

    assert exact.batches == [5, 5, 2]
    assert padded.batches == [5, 5, 5]
    assert result.size == page.size
