"""Tests for auto-adaptive cross-device hardware backend selection and benchmarking."""

from __future__ import annotations

from pathlib import Path

from edge_pipeline.export_models import export_for_current_device
from edge_pipeline.runtime import (
    AdaptiveInferenceSession,
    HardwareCapabilities,
    InferenceBackend,
    benchmark_runtime,
    probe_hardware,
    select_backend,
)


def _make_caps(**overrides: object) -> HardwareCapabilities:
    base: dict[str, object] = {
        "os_name": "Linux",
        "arch": "x86_64",
        "cpu_brand": "Generic CPU",
        "is_jetson": False,
        "has_nvidia_gpu": False,
        "has_tensorrt": False,
        "has_apple_silicon": False,
        "has_coreml": False,
        "has_mps": False,
        "has_intel_cpu_or_igpu": False,
        "has_openvino": False,
        "has_onnxruntime": True,
        "total_ram_gb": 16.0,
        "device_label": "Test Host",
    }
    base.update(overrides)
    return HardwareCapabilities(**base)  # type: ignore[arg-type]


def test_selects_tensorrt_on_nvidia_jetson() -> None:
    caps = _make_caps(is_jetson=True, has_nvidia_gpu=True, has_tensorrt=True, arch="aarch64")
    sel = select_backend(caps)
    assert sel.backend == InferenceBackend.TENSORRT_FP16
    assert sel.precision == "FP16"
    assert sel.artifact_extension == ".engine"


def test_selects_coreml_on_apple_silicon() -> None:
    caps = _make_caps(
        os_name="Darwin", arch="arm64", has_apple_silicon=True, has_coreml=True, has_mps=True
    )
    sel = select_backend(caps)
    assert sel.backend == InferenceBackend.COREML_MPS
    assert sel.artifact_extension == ".mlpackage"


def test_selects_openvino_on_intel() -> None:
    caps = _make_caps(has_intel_cpu_or_igpu=True, has_openvino=True)
    sel = select_backend(caps)
    assert sel.backend == InferenceBackend.OPENVINO
    assert sel.execution_provider == "OpenVINOExecutionProvider"


def test_selects_onnx_int8_on_arm_4gb() -> None:
    caps = _make_caps(arch="aarch64", total_ram_gb=4.0)
    sel = select_backend(caps)
    assert sel.backend == InferenceBackend.ONNXRUNTIME_INT8
    assert sel.precision == "INT8"


def test_selects_onnx_fp32_on_generic_x86() -> None:
    caps = _make_caps(arch="x86_64", total_ram_gb=32.0)
    sel = select_backend(caps)
    assert sel.backend == InferenceBackend.ONNXRUNTIME_FP32


def test_probe_benchmark_and_export_dispatch(tmp_path: Path) -> None:
    caps = probe_hardware()
    assert caps.total_ram_gb > 0
    bench = benchmark_runtime(
        num_frames=8, batch_size=4, width=160, height=120, output_path=tmp_path / "bench.json"
    )
    assert bench["measured_fps"] > 0
    assert (tmp_path / "bench.json").exists()

    session = AdaptiveInferenceSession()
    assert session.selection.backend in set(InferenceBackend)

    dummy_onnx = tmp_path / "yolo_disaster.onnx"
    dummy_onnx.write_bytes(b"")
    export_res = export_for_current_device(
        dummy_onnx,
        tmp_path,
        selection=select_backend(_make_caps(arch="x86_64", total_ram_gb=32.0)),
    )
    assert export_res.backend == InferenceBackend.ONNXRUNTIME_FP32
