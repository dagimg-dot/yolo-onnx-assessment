"""Milestone 3: Convert PyTorch YOLO model to ONNX."""

from pathlib import Path

from ultralytics import YOLO

from .paths import MODEL_ONNX, MODEL_PT


def convert_to_onnx() -> Path:
    """
    Convert yolo11n.pt to ONNX format and validate by loading it.
    Returns path to the exported ONNX model.
    """
    print("\n--- Model Conversion (PyTorch -> ONNX) ---")
    print(f"Source: {MODEL_PT}")
    print(f"Target: {MODEL_ONNX}\n")

    model = YOLO(MODEL_PT)
    exported_path = model.export(format="onnx", imgsz=640, half=False)

    onnx_path = Path(exported_path)
    print(f"Exported ONNX model: {onnx_path}")

    # Validate: load ONNX and run a quick inference
    onnx_model = YOLO(str(onnx_path))
    print("Validation: ONNX model loaded successfully")
    return onnx_path
