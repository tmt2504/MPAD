#!/usr/bin/env python3
"""Median CPU time per test image of MPAD: backbone forward pass, patch scoring, and anomaly map + image score.

Float32 backbone on the CPU, batch 1, the default PyTorch thread count. Each image is decoded before the clock
starts. One warm-up pass, then one timed forward pass per test image; the scoring step and the map step are
repeated 15 times per image. Medians over the test images are reported. The support image only provides a model
to score against (fitted without rotations here, since fitting is not timed).

Example (six test images, as used for the reported numbers):

  python experiments/time_cpu.py --support /data/mvtec/bottle/train/good/037.png --test \
      /data/mvtec/bottle/test/broken_large/000.png /data/mvtec/cable/test/bent_wire/000.png \
      /data/mvtec/screw/test/good/000.png /data/mvtec/carpet/test/color/000.png \
      /data/VisA_pytorch/1cls/pcb1/test/bad/000.JPG /data/VisA_pytorch/1cls/macaroni1/test/bad/000.JPG

  # a smaller backbone at about the same relative depth
  python experiments/time_cpu.py --backbone facebook/dinov2-with-registers-small --block 9 --support ... --test ...
"""
import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mpad import BACKBONE, BLOCK, MPAD, RESOLUTION, anomaly_map  # noqa: E402

REPETITIONS = 15


def median_ms(function):
    times = []
    for _ in range(REPETITIONS):
        start = perf_counter()
        function()
        times.append(1000 * (perf_counter() - start))
    return float(np.median(times))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--support", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--backbone", default=BACKBONE)
    ap.add_argument("--block", type=int, default=BLOCK)
    ap.add_argument("--resolution", type=int, default=RESOLUTION)
    ap.add_argument("--out", type=Path, help="optional JSON file for the measurements")
    args = ap.parse_args()

    model = MPAD("cpu", args.backbone, args.resolution, args.block).fit([args.support], rotate=False)
    images = []
    for path in args.test:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))

    model.tokens(images[0])                                   # warm-up
    forward, scoring, mapping = [], [], []
    for path, image in zip(args.test, images):
        start = perf_counter()
        tokens = model.tokens(image)
        forward.append(perf_counter() - start)
        scoring.append(median_ms(lambda: model.patch_scores(tokens)))
        grid = model.patch_scores(tokens).numpy().reshape(model.grid, model.grid)
        mapping.append(median_ms(lambda: anomaly_map(grid, model.resolution)))
        print(f"forward {forward[-1]:.2f} s, scoring {scoring[-1]:.1f} ms, map {mapping[-1]:.2f} ms  {path}", flush=True)

    result = {
        "backbone": args.backbone, "block": args.block, "resolution": args.resolution,
        "threads": torch.get_num_threads(), "torch": torch.__version__, "platform": platform.platform(),
        "processor": platform.processor(), "test_images": args.test,
        "forward_s_median": float(np.median(forward)),
        "scoring_ms_median": float(np.median(scoring)),
        "map_and_image_score_ms_median": float(np.median(mapping)),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
