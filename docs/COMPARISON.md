# PyTorch vs ONNX Comparison

This document describes the comparison module (Milestone 5) that analyzes differences between YOLO model inference in PyTorch and ONNX runtimes.

## Overview

The comparison takes detection outputs from both backends and:

1. **Matches** detections by class label and spatial overlap (IoU)
2. **Computes metrics** for matched pairs
3. **Generates a visual report** with matplotlib

## Metrics

| Metric | Description |
|--------|-------------|
| **Detection count** | Total detections from PyTorch vs ONNX |
| **Matched pairs** | Detections that share the same class and overlap (IoU > 0) |
| **IoU** | Intersection over Union between matched boxes (mean, min, max) |
| **Confidence diff** | Absolute difference in confidence scores for matched pairs |
| **Unmatched** | PyTorch-only and ONNX-only detections |

## Matching Logic

- Two detections are **matched** if they have the same class label and their bounding boxes overlap.
- Matching is **greedy**: candidate pairs (same label, IoU > 0) are sorted by IoU descending; each PyTorch detection is assigned at most one ONNX partner, and vice versa.
- **Unmatched** detections are those with no partner after this process.

## IoU (Intersection over Union)

For two boxes in `[x1, y1, x2, y2]` format:

```
IoU = intersection_area / (area_a + area_b - intersection_area)
```

- IoU = 1.0: boxes are identical
- IoU = 0.0: no overlap

## Output

### Console

Printed summary:

```
--- PyTorch vs ONNX Comparison ---
PyTorch detections: 12
ONNX detections: 12
Matched pairs: 11
IoU: mean=0.942 min=0.721 max=1.000
Confidence diff: mean_abs=0.018 max=0.052
Unmatched PyTorch: 1 (person)
Unmatched ONNX: 1 (car)

Comparison report saved to: outputs/comparison/comparison_report.png
```

### Visual Report

`outputs/comparison/comparison_report.png` contains:

| Panel | Content |
|-------|---------|
| **PyTorch** | Original image with PyTorch boxes (green) |
| **ONNX** | Original image with ONNX boxes (blue) |
| **Overlay** | Both box sets on same image |
| **Metrics** | IoU bar chart per matched pair + confidence scatter (PyTorch vs ONNX) |

The confidence scatter plots matched pairs; points near the diagonal (y=x) indicate similar confidence scores between backends.

## Usage

Run the full pipeline (includes comparison):

```bash
uv run python -m src.main
```

Run comparison only (requires ONNX model from prior `--convert`):

```bash
uv run python -m src.main --compare
```

The `--compare` step automatically runs PyTorch and ONNX inference to obtain detections, then runs the comparison.
