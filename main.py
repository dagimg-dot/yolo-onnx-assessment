"""PyTorch inference with YOLO11."""

from pathlib import Path

from ultralytics import YOLO

MODEL_PATH = Path("assets/yolo11n.pt")
IMAGE_PATH = Path("assets/main-image.png")
OUTPUT_DIR = Path("outputs")


def run_pytorch_inference() -> None:
    """Load YOLO model, run inference, print detections, save labeled image."""
    model = YOLO(MODEL_PATH)
    results = model.predict(
        IMAGE_PATH,
        save=True,
        project=OUTPUT_DIR.as_posix(),
        name="pytorch",
    )

    result = results[0]
    boxes = result.boxes

    print("\n--- PyTorch Inference Results ---")
    print(f"Image: {IMAGE_PATH}")
    print(f"Detections: {len(boxes)}\n")

    for i, box in enumerate(boxes):
        xyxy = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        print(f"Detection {i + 1}: {label} ({conf:.2f}) @ [{xyxy[0]:.0f}, {xyxy[1]:.0f}, {xyxy[2]:.0f}, {xyxy[3]:.0f}]")

    output_path = OUTPUT_DIR / "pytorch" / f"{IMAGE_PATH.stem}.png"
    print(f"\nLabeled image saved to: {output_path}")


def main() -> None:
    run_pytorch_inference()


if __name__ == "__main__":
    main()
