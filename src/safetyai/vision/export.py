# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""Export the PPE detector for edge / production inference.

Usage::

    python -m safetyai.vision.export --format onnx              # CPU servers, ONNX Runtime
    python -m safetyai.vision.export --format engine --half     # NVIDIA TensorRT (Jetson, GPU)
    python -m safetyai.vision.export --format openvino          # Intel CPUs / iGPU

The exported file loads with the same code: ``--weights models/ppe_yolo.onnx``.
"""

from __future__ import annotations

import argparse

from safetyai.config import PPE_WEIGHTS_PATH


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--weights", default=str(PPE_WEIGHTS_PATH))
    p.add_argument("--format", default="onnx", choices=["onnx", "engine", "openvino", "tflite"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--half", action="store_true", help="FP16 (GPU/TensorRT)")
    args = p.parse_args()

    from ultralytics import YOLO

    out = YOLO(args.weights).export(format=args.format, imgsz=args.imgsz, half=args.half)
    print(f"Exported to {out}")


if __name__ == "__main__":
    main()
