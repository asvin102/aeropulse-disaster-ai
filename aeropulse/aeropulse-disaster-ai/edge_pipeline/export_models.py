"""Cross-device model export utilities (ONNX, TensorRT FP16, CoreML, OpenVINO)."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

from core.logging import get_logger

from edge_pipeline.runtime import InferenceBackend, RuntimeSelection, select_backend

logger = get_logger("edge_pipeline.export_models")


@dataclass(frozen=True)
class ExportArtifactResult:
    """Result metadata from a model export or quantization operation."""

    backend: InferenceBackend
    source_path: Path
    output_path: Path
    precision: str
    exported: bool
    message: str


def export_to_tensorrt_fp16(onnx_path: Path, engine_path: Path) -> ExportArtifactResult:
    """Export an ONNX hazard detector to a TensorRT FP16 `.engine` plan."""
    if importlib.util.find_spec("tensorrt") is None:
        return ExportArtifactResult(
            backend=InferenceBackend.TENSORRT_FP16,
            source_path=onnx_path,
            output_path=engine_path,
            precision="FP16",
            exported=False,
            message="TensorRT SDK not installed on host; skipped native .engine build.",
        )
    import tensorrt as trt

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, trt_logger)
    with onnx_path.open("rb") as f:
        if not parser.parse(f.read()):
            return ExportArtifactResult(
                backend=InferenceBackend.TENSORRT_FP16,
                source_path=onnx_path,
                output_path=engine_path,
                precision="FP16",
                exported=False,
                message="Failed to parse ONNX graph into TensorRT network.",
            )
    config = builder.create_builder_config()
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    serialized = builder.build_serialized_network(network, config)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    return ExportArtifactResult(
        backend=InferenceBackend.TENSORRT_FP16,
        source_path=onnx_path,
        output_path=engine_path,
        precision="FP16",
        exported=True,
        message="TensorRT FP16 engine built successfully.",
    )


def export_to_coreml(onnx_path: Path, mlpackage_path: Path) -> ExportArtifactResult:
    """Convert an ONNX model to Apple CoreML `.mlpackage` for ANE/MPS acceleration."""
    if importlib.util.find_spec("coremltools") is None:
        return ExportArtifactResult(
            backend=InferenceBackend.COREML_MPS,
            source_path=onnx_path,
            output_path=mlpackage_path,
            precision="FP16",
            exported=False,
            message="coremltools not installed on host; skipped .mlpackage build.",
        )
    import coremltools as ct

    model = ct.converters.onnx.convert(model=str(onnx_path))
    mlpackage_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(mlpackage_path))
    return ExportArtifactResult(
        backend=InferenceBackend.COREML_MPS,
        source_path=onnx_path,
        output_path=mlpackage_path,
        precision="FP16",
        exported=True,
        message="CoreML .mlpackage exported successfully.",
    )


def export_to_openvino(onnx_path: Path, xml_path: Path) -> ExportArtifactResult:
    """Convert an ONNX model to OpenVINO Intermediate Representation (`.xml`/`.bin`)."""
    if importlib.util.find_spec("openvino") is None:
        return ExportArtifactResult(
            backend=InferenceBackend.OPENVINO,
            source_path=onnx_path,
            output_path=xml_path,
            precision="FP16",
            exported=False,
            message="openvino not installed on host; skipped IR conversion.",
        )
    import openvino as ov

    ov_model = ov.convert_model(str(onnx_path))
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=True)
    return ExportArtifactResult(
        backend=InferenceBackend.OPENVINO,
        source_path=onnx_path,
        output_path=xml_path,
        precision="FP16",
        exported=True,
        message="OpenVINO FP16 IR model saved successfully.",
    )


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False


def quantize_onnx_int8(onnx_path: Path, int8_path: Path) -> ExportArtifactResult:
    """Apply dynamic INT8 weight quantization via onnxruntime.quantization."""
    if not _module_available("onnxruntime.quantization") or not onnx_path.exists():
        return ExportArtifactResult(
            backend=InferenceBackend.ONNXRUNTIME_INT8,
            source_path=onnx_path,
            output_path=int8_path,
            precision="INT8",
            exported=False,
            message="ONNX model or quantization module unavailable; skipped INT8 quantization.",
        )
    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    return ExportArtifactResult(
        backend=InferenceBackend.ONNXRUNTIME_INT8,
        source_path=onnx_path,
        output_path=int8_path,
        precision="INT8",
        exported=True,
        message="ONNX INT8 quantized model exported successfully.",
    )


def export_for_current_device(
    onnx_path: Path,
    output_dir: Path,
    selection: RuntimeSelection | None = None,
) -> ExportArtifactResult:
    """Export the model artifact matching the auto-detected hardware backend."""
    sel = selection or select_backend()
    stem = onnx_path.stem
    if sel.backend == InferenceBackend.TENSORRT_FP16:
        return export_to_tensorrt_fp16(onnx_path, output_dir / f"{stem}.engine")
    if sel.backend == InferenceBackend.COREML_MPS:
        return export_to_coreml(onnx_path, output_dir / f"{stem}.mlpackage")
    if sel.backend == InferenceBackend.OPENVINO:
        return export_to_openvino(onnx_path, output_dir / f"{stem}.xml")
    if sel.backend == InferenceBackend.ONNXRUNTIME_INT8:
        return quantize_onnx_int8(onnx_path, output_dir / f"{stem}_int8.onnx")
    return ExportArtifactResult(
        backend=InferenceBackend.ONNXRUNTIME_FP32,
        source_path=onnx_path,
        output_path=onnx_path,
        precision="FP32",
        exported=onnx_path.exists(),
        message="Using FP32 ONNX artifact directly.",
    )
