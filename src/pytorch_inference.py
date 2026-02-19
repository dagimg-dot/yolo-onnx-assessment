"""Milestone 2: PyTorch inference with YOLO11."""

from ultralytics import YOLO

from .paths import IMAGE, MODEL_PT, OUTPUT_DIR


def run_pytorch_inference() -> list[dict]:
    """
    Load YOLO model, run inference, print detections, save labeled image.
    Returns list of detections for comparison: {"label": str, "conf": float, "xyxy": [x1,y1,x2,y2]}
    """
    model = YOLO(MODEL_PT)
    results = model.predict(
        IMAGE,
        save=True,
        project=OUTPUT_DIR.as_posix(),
        name="pytorch",
    )

    result = results[0]
    boxes = result.boxes
    detections: list[dict] = []

    print("\n--- PyTorch Inference Results ---")
    print(f"Image: {IMAGE}")
    print(f"Detections: {len(boxes)}\n")

    for i, box in enumerate(boxes):
        xyxy = [float(x) for x in box.xyxy[0].tolist()]
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        detections.append({"label": label, "conf": conf, "xyxy": xyxy})
        print(f"Detection {i + 1}: {label} ({conf:.2f}) @ [{xyxy[0]:.0f}, {xyxy[1]:.0f}, {xyxy[2]:.0f}, {xyxy[3]:.0f}]")

    output_path = OUTPUT_DIR / "pytorch" / f"{IMAGE.stem}.png"
    print(f"\nLabeled image saved to: {output_path}")
    return detections
