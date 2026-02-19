# YOLO ONNX Assessment

YOLO11 PyTorch-to-ONNX pipeline: inference, conversion, and comparison.

## Quick Start

```bash
uv sync
uv run python -m src.main
```

## Usage

| Command | Description |
|--------|-------------|
| `uv run python -m src.main` | Run all steps |
| `uv run python -m src.main --pytorch` | PyTorch inference only |
| `uv run python -m src.main --convert` | Convert to ONNX only |
| `uv run python -m src.main --onnx` | ONNX inference only |
| `uv run python -m src.main --compare` | Comparison only |

## Project Structure

```
src/
├── main.py           # Entry point (orchestrator)
├── pytorch_inference.py
├── conversion.py
├── onnx_inference.py
├── comparison.py     # IoU + visual report
└── paths.py

assets/               # yolo11n.pt, main-image.png
outputs/              # Labeled images, ONNX model, comparison report
```

## Documentation

- [Comparison module](docs/COMPARISON.md) — metrics, matching logic, and output format
