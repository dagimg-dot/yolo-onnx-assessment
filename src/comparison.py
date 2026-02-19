"""Milestone 5: Compare PyTorch vs ONNX predictions with IoU and visualizations."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpecFromSubplotSpec

from .paths import IMAGE, OUTPUT_DIR


def box_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute IoU for two boxes in xyxy format [x1, y1, x2, y2]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter_area

    if union <= 0:
        return 0.0
    return inter_area / union


def match_detections(
    pt_dets: list[dict], onnx_dets: list[dict]
) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    """
    Match PyTorch detections to ONNX detections by same label + highest IoU.
    Returns: (matches as (pt_idx, onnx_idx, iou), unmatched_pt_indices, unmatched_onnx_indices)
    """
    matches: list[tuple[int, int, float]] = []
    used_onnx: set[int] = set()

    candidates: list[tuple[float, int, int]] = []
    for i, pt in enumerate(pt_dets):
        for j, onnx in enumerate(onnx_dets):
            if pt["label"] != onnx["label"]:
                continue
            iou = box_iou(pt["xyxy"], onnx["xyxy"])
            if iou > 0:
                candidates.append((iou, i, j))

    candidates.sort(reverse=True, key=lambda x: x[0])
    used_pt: set[int] = set()

    for iou, i, j in candidates:
        if i not in used_pt and j not in used_onnx:
            matches.append((i, j, iou))
            used_pt.add(i)
            used_onnx.add(j)

    unmatched_pt = set(range(len(pt_dets))) - used_pt
    unmatched_onnx = set(range(len(onnx_dets))) - used_onnx
    return matches, unmatched_pt, unmatched_onnx


def compute_metrics(
    pt_dets: list[dict],
    onnx_dets: list[dict],
    matches: list[tuple[int, int, float]],
) -> dict:
    """Compute summary metrics from matched pairs."""
    if not matches:
        return {
            "mean_iou": 0.0,
            "min_iou": 0.0,
            "max_iou": 0.0,
            "mean_conf_diff": 0.0,
            "max_conf_diff": 0.0,
        }

    ious = [m[2] for m in matches]
    conf_diffs = [
        abs(pt_dets[m[0]]["conf"] - onnx_dets[m[1]]["conf"]) for m in matches
    ]

    return {
        "mean_iou": sum(ious) / len(ious),
        "min_iou": min(ious),
        "max_iou": max(ious),
        "mean_conf_diff": sum(conf_diffs) / len(conf_diffs),
        "max_conf_diff": max(conf_diffs),
    }


def _draw_boxes(ax, image, detections, color: str, label: str) -> None:
    """Draw bounding boxes on an axis."""
    ax.imshow(image)
    for d in detections:
        x1, y1, x2, y2 = d["xyxy"]
        rect = mpatches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2, edgecolor=color, facecolor="none",
        )
        ax.add_patch(rect)
        ax.annotate(
            f"{d['label']} {d['conf']:.2f}",
            (x1, y1 - 4),
            fontsize=8,
            color=color,
            fontweight="bold",
        )
    ax.set_title(label)
    ax.axis("off")


def plot_comparison(
    image_path: Path,
    pt_dets: list[dict],
    onnx_dets: list[dict],
    matches: list[tuple[int, int, float]],
    metrics: dict,
) -> Path:
    """Create comparison figure and save to outputs/comparison/."""
    img_bgr = cv2.imread(str(image_path))
    image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    out_dir = OUTPUT_DIR / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "comparison_report.png"

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # A: PyTorch boxes (green)
    _draw_boxes(axes[0, 0], image, pt_dets, "lime", "PyTorch")

    # B: ONNX boxes (blue)
    _draw_boxes(axes[0, 1], image, onnx_dets, "deepskyblue", "ONNX")

    # C: Overlay both (PyTorch green, ONNX blue)
    axes[1, 0].imshow(image)
    for d in pt_dets:
        x1, y1, x2, y2 = d["xyxy"]
        rect = mpatches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=1.5, edgecolor="lime", facecolor="none", alpha=0.8,
        )
        axes[1, 0].add_patch(rect)
    for d in onnx_dets:
        x1, y1, x2, y2 = d["xyxy"]
        rect = mpatches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=1.5, edgecolor="deepskyblue", facecolor="none", alpha=0.8,
        )
        axes[1, 0].add_patch(rect)
    axes[1, 0].set_title("Overlay (green=PyTorch, blue=ONNX)")
    axes[1, 0].axis("off")

    # D: IoU bar chart + confidence scatter (subdivide bottom-right cell)
    subplot_spec = axes[1, 1].get_subplotspec()
    axes[1, 1].remove()
    gs = GridSpecFromSubplotSpec(2, 1, subplot_spec=subplot_spec, hspace=0.3)
    ax_iou = fig.add_subplot(gs[0])
    ax_conf = fig.add_subplot(gs[1])

    if matches:
        ious = [m[2] for m in matches]
        ax_iou.bar(range(len(ious)), ious, color="steelblue", alpha=0.8)
        ax_iou.axhline(y=metrics["mean_iou"], color="red", linestyle="--", label=f"Mean={metrics['mean_iou']:.3f}")
        ax_iou.set_ylabel("IoU")
        ax_iou.set_title("IoU per matched pair")
        ax_iou.legend(fontsize=8)

        pt_confs = [pt_dets[m[0]]["conf"] for m in matches]
        onnx_confs = [onnx_dets[m[1]]["conf"] for m in matches]
        ax_conf.scatter(pt_confs, onnx_confs, alpha=0.7, s=50)
        ax_conf.plot([0, 1], [0, 1], "k--", alpha=0.5, label="y=x")
        ax_conf.set_xlabel("PyTorch confidence")
        ax_conf.set_ylabel("ONNX confidence")
        ax_conf.set_title("Confidence correlation (matched pairs)")
        ax_conf.set_xlim(0, 1)
        ax_conf.set_ylim(0, 1)
    else:
        ax_iou.text(0.5, 0.5, "No matched pairs", ha="center", va="center", fontsize=12)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def run_comparison(pytorch_dets: list[dict], onnx_dets: list[dict]) -> None:
    """
    Compare detections from PyTorch and ONNX models.
    Computes IoU, matches detections, prints metrics, and saves a visual report.
    """
    print("\n--- PyTorch vs ONNX Comparison ---")
    print(f"PyTorch detections: {len(pytorch_dets)}")
    print(f"ONNX detections: {len(onnx_dets)}")

    matches, unmatched_pt, unmatched_onnx = match_detections(pytorch_dets, onnx_dets)
    metrics = compute_metrics(pytorch_dets, onnx_dets, matches)

    print(f"Matched pairs: {len(matches)}")
    if matches:
        print(f"IoU: mean={metrics['mean_iou']:.3f} min={metrics['min_iou']:.3f} max={metrics['max_iou']:.3f}")
        print(f"Confidence diff: mean_abs={metrics['mean_conf_diff']:.3f} max={metrics['max_conf_diff']:.3f}")
    if unmatched_pt:
        labels = [pytorch_dets[i]["label"] for i in unmatched_pt]
        print(f"Unmatched PyTorch: {len(unmatched_pt)} ({', '.join(labels)})")
    if unmatched_onnx:
        labels = [onnx_dets[i]["label"] for i in unmatched_onnx]
        print(f"Unmatched ONNX: {len(unmatched_onnx)} ({', '.join(labels)})")

    if not IMAGE.exists():
        print(f"\nSkipping plot: image not found at {IMAGE}")
        return

    out_path = plot_comparison(IMAGE, pytorch_dets, onnx_dets, matches, metrics)
    print(f"\nComparison report saved to: {out_path}")
