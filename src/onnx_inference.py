"""Milestone 4: ONNX inference with YOLO11."""

from pathlib import Path

from ultralytics import YOLO

from .paths import IMAGE, OUTPUT_DIR


def run_onnx_inference(onnx_path: Path) -> list[dict]:
    """
    Run inference using the ONNX model.
    Returns list of detections: {"label": str, "conf": float, "xyxy": [x1,y1,x2,y2]}
    """
    print("\n--- ONNX Inference Results ---")
    print(f"Model: {onnx_path}")
    print(f"Image: {IMAGE}\n")

    model = YOLO(str(onnx_path))
    results = model.predict(
        IMAGE,
        save=True,
        project=OUTPUT_DIR.as_posix(),
        name="onnx",
    )

    result = results[0]
    boxes = result.boxes
    detections: list[dict] = []

    print(f"Detections: {len(boxes)}\n")

    for i, box in enumerate(boxes):
        xyxy = [float(x) for x in box.xyxy[0].tolist()]
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        detections.append({"label": label, "conf": conf, "xyxy": xyxy})
        print(f"Detection {i + 1}: {label} ({conf:.2f}) @ [{xyxy[0]:.0f}, {xyxy[1]:.0f}, {xyxy[2]:.0f}, {xyxy[3]:.0f}]")

    output_path = OUTPUT_DIR / "onnx" / f"{IMAGE.stem}.png"
    print(f"\nLabeled image saved to: {output_path}")
    return detections
