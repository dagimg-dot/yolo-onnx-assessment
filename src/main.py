"""Orchestrator entry point: runs milestones individually or all."""

import argparse

from .comparison import run_comparison
from .conversion import convert_to_onnx
from .onnx_inference import run_onnx_inference
from .paths import MODEL_ONNX
from .pytorch_inference import run_pytorch_inference


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YOLO ONNX Assessment - run individual milestones or all",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.main              Run all steps
  python -m src.main --pytorch    Run PyTorch inference only
  python -m src.main --convert   Convert model to ONNX only
  python -m src.main --onnx      Run ONNX inference only (requires --convert first)
  python -m src.main --compare   Run comparison only (runs both inferences, needs ONNX)
""",
    )
    parser.add_argument("--pytorch", action="store_true", help="Milestone 2: PyTorch inference")
    parser.add_argument("--convert", action="store_true", help="Milestone 3: Convert to ONNX")
    parser.add_argument("--onnx", action="store_true", help="Milestone 4: ONNX inference")
    parser.add_argument("--compare", action="store_true", help="Milestone 5: Compare PyTorch vs ONNX")
    args = parser.parse_args()

    run_all = not any([args.pytorch, args.convert, args.onnx, args.compare])

    print("=== YOLO ONNX Assessment ===")

    pytorch_dets: list = []
    onnx_dets: list = []
    onnx_path = MODEL_ONNX

    if run_all or args.pytorch:
        pytorch_dets = run_pytorch_inference()

    if run_all or args.convert:
        onnx_path = convert_to_onnx()

    if run_all or args.onnx:
        if not onnx_path.exists():
            print(f"\nError: ONNX model not found at {onnx_path}. Run --convert first.")
            return
        onnx_dets = run_onnx_inference(onnx_path)

    if run_all or args.compare:
        if not onnx_path.exists():
            print(f"\nError: ONNX model not found at {onnx_path}. Run --convert first.")
            return
        if not pytorch_dets:
            pytorch_dets = run_pytorch_inference()
        if not onnx_dets:
            onnx_dets = run_onnx_inference(onnx_path)
        run_comparison(pytorch_dets, onnx_dets)

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
