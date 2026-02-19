"""Shared paths for assets and outputs."""

from pathlib import Path

ASSETS = Path("assets")
MODEL_PT = ASSETS / "yolo11n.pt"
MODEL_ONNX = ASSETS / "yolo11n.onnx"
IMAGE = ASSETS / "main-image.png"
OUTPUT_DIR = Path("outputs")
