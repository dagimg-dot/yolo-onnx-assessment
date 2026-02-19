# YOLO ONNX Assessment — Milestone Guide

## Context & Deliverables

You will receive two files:

- **yolo11n.pt** — YOLO model in PyTorch format
- **image.png** — Sample image for testing

---

## Tasks Overview

| # | Milestone | Status |
|---|-----------|--------|
| 1 | Run PyTorch inference on `image.png` | ☐ |
| 2 | Convert `yolo11n.pt` to ONNX and validate | ☐ |
| 3 | Run ONNX inference on `image.png` | ☐ |
| 4 | Record video walkthrough with audio | ☐ |

---

## Detailed Milestones

### Milestone 1: Environment Setup

- [ ] Create a fresh development environment (Python venv or Docker)
- [ ] Install required libraries: `torch`, `onnx`, `onnxruntime`, etc.
- [ ] Confirm PyTorch model and ONNX conversion tools work

**Required:** Use AI-assisted tools (Cursor Pro, Windsurf, etc.) and explain in your video how you used them.

> 📎 [Coding Guidelines Video](https://www.youtube.com/watch?v=faPSZV5XwyI)

---

### Milestone 2: PyTorch Inference

- [ ] Load `yolo11n.pt` in PyTorch
- [ ] Run inference on `image.png`
- [ ] Output results:
  - Bounding box coordinates
  - Labels
  - Labeled output image showing detections

---

### Milestone 3: Model Conversion to ONNX

- [ ] Convert `yolo11n.pt` from PyTorch to ONNX
- [ ] Validate the ONNX model by running inference in your environment

---

### Milestone 4: ONNX Inference

- [ ] Run inference on `image.png` using the ONNX model
- [ ] Output results in human-readable format:
  - Console logs
  - Bounding box overlays
  - Or similar visualization

---

### Milestone 5 (Optional): IoU Comparison

- [ ] Visualize and compare PyTorch vs ONNX predictions
- [ ] Include IoU comparison or chart to show alignment of detections
- [ ] Document any discrepancies between outputs

---

### Milestone 6: Video Submission

**Screen recording** — Show:

- Environment setup
- Package installation
- Model conversion
- Running both models

**Audio (mandatory)** — Include:

- Step-by-step explanation of your thought process
- How you used Cursor AI Agent (or similar) to solve the task

**Optional:** Face cam for a more personal touch

**Recommended tools:** Loom or similar (screen + audio capture)

---

## What to Submit

| Item | Details |
|------|---------|
| Video | Full walkthrough + audio (max 60 minutes) |
| Format | Single video — merge multiple recordings if needed |
| Hosting | Loom link or Google Drive |

---

## Evaluation Criteria

| Criterion | What is assessed |
|-----------|------------------|
| **Completeness** | Successful inference in both PyTorch and ONNX |
| **Environment Setup** | Quality of configuration from scratch |
| **AI Tool Usage** | Effective use of AI-assisted coding |
| **Clarity of Explanation** | Detail and clarity in your "think aloud" process |
| **Correctness** | Sensible bounding boxes, labels, and outputs |
