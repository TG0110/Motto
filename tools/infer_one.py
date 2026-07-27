"""Run motto inference on one image."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-image motto inference.")
    parser.add_argument("--checkpoint_path", required=True, help="Path to a motto checkpoint.")
    parser.add_argument("--image_path", required=True, help="Image to run inference on.")
    parser.add_argument("--phrase", default="object", help="Target phrase used by the default question template.")
    parser.add_argument("--processor_path", default=None, help="Processor path. Defaults to checkpoint_path.")
    parser.add_argument("--question", default=None, help="Full question. Overrides the default phrase template.")
    parser.add_argument("--output_path", default="vis_auto_trigger.jpg", help="Where to save the visualization.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, etc.")
    parser.add_argument("--dtype", default="auto", choices=["auto", "float32", "fp32", "bfloat16", "bf16", "float16", "fp16"])
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--score_threshold", type=float, default=0.5)
    parser.add_argument("--nms_iou_threshold", type=float, default=0.3)
    parser.add_argument("--topk", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from motto.inference import InferenceConfig, run_single_image_inference

    config = InferenceConfig(**vars(args))
    result = run_single_image_inference(config)

    print("Question:")
    print(result["question"])
    print("\nGenerated text:")
    print(result["text"])
    print(f"\nDetector triggered: {result['det_mask']}")
    print(f"Visualization: {result['output_path']}")

    scores = result["scores"]
    boxes = result["boxes"]
    if len(scores) == 0:
        print("No boxes passed the score/NMS filters.")
        return

    print("\nTop boxes:")
    for rank, (box, score) in enumerate(zip(boxes[:5], scores[:5]), start=1):
        values = ", ".join(f"{v:.3f}" for v in box.tolist())
        print(f"{rank}. score={score.item():.4f} box=[{values}]")


if __name__ == "__main__":
    main()
