#!/usr/bin/env python3
"""MPAD (Mahalanobis Patch Anomaly Detection): training-free few-shot industrial anomaly detection, in one file.

Nothing is trained. A frozen DINOv2-G backbone turns an image (672 x 672 pixels) into one token per cell of a 48 x 48
grid: the output of block 29 of its 40 blocks. Then

  1. Support.  The tokens of the support image(s) and of their 35 rotations (10 degree steps) give one mean m and one
     full covariance matrix S per product category.
  2. Patch score.  Each test token x_t is scored by its squared Mahalanobis distance a_t = (x_t - m)' S^-1 (x_t - m).
  3. Output.  The 48 x 48 scores are upsampled to the image resolution and smoothed into an anomaly map; the image
     score is the mean of the top 1 % of the map.

Use as a library:
    model = MPAD().fit(["good.png"])
    anomaly_map, image_score = model.predict("test.png")

or from the command line:
    python mpad.py --support good.png --test a.png b.png --out results/

Requires: torch, transformers, numpy, opencv-python, pillow.
"""
import argparse
import os

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

BACKBONE = "facebook/dinov2-with-registers-giant"   # 40 blocks, patch 14, 4 register tokens
RESOLUTION = 672                                    # 672 / 14 = 48 cells per side
BLOCK = 29                                          # token of a cell = output of this block
ANGLES = tuple(range(10, 360, 10))                  # 35 rotations of every support image
TOP_FRACTION = 0.01                                 # image score = mean of this fraction of the map


class MPAD:
    def __init__(self, device=None, backbone=BACKBONE, resolution=RESOLUTION, block=BLOCK):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained(backbone)
        self.backbone = AutoModel.from_pretrained(backbone).eval().to(self.device)
        self.backbone.encoder.layer = self.backbone.encoder.layer[:block]          # the forward pass stops after it
        cfg = self.backbone.config
        self.resolution = resolution
        self.grid = resolution // cfg.patch_size
        self.skip = 1 + getattr(cfg, "num_register_tokens", 0)                      # class token and register tokens
        self.block = block
        self.mean = self.whiten = None

    @torch.no_grad()
    def tokens(self, image):
        """(cells, features) float32 array: one token per cell of a PIL image"""
        size = {"height": self.resolution, "width": self.resolution}
        inputs = self.processor(images=[image], return_tensors="pt", do_resize=True, size=size, do_center_crop=False,
                                crop_size=size).to(self.device)
        hidden = self.backbone(**inputs, output_hidden_states=True).hidden_states[self.block]
        n = self.grid * self.grid
        return hidden[0, self.skip:self.skip + n].float().cpu().numpy()

    def fit(self, images, rotate=True):
        """Mean and full covariance of the tokens of the support image(s) and of their rotations.

        images: paths or PIL images. rotate=False for products whose orientation matters (transistor in MVTec AD).
        """
        total = None
        for image in images:
            im = _open(image)
            s = xtx = None; n = 0
            for angle in (None,) + (ANGLES if rotate else ()):
                view = im if angle is None else im.rotate(angle, Image.NEAREST, False, None, fillcolor=(0, 0, 0))
                x = torch.from_numpy(self.tokens(view)).double()
                s = x.sum(0) if s is None else s + x.sum(0)
                xtx = x.T @ x if xtx is None else xtx + x.T @ x
                n += len(x)
            total = (s, xtx, n) if total is None else (total[0] + s, total[1] + xtx, total[2] + n)
        return self.fit_statistics(*total)

    def fit_statistics(self, s, xtx, n):
        """the same from the sum, the sum of outer products and the number of support tokens (float64 tensors)"""
        m = s / n
        C = (xtx - torch.outer(m, s) - torch.outer(s, m) + n * torch.outer(m, m)) / max(n - 1, 1)
        ev, U = torch.linalg.eigh(C); o = ev.argsort(descending=True); ev, U = ev[o].clamp_min(0), U[:, o]
        self.mean = m
        self.whiten = U / ev.clamp_min(1e-12 * ev[0]).sqrt()    # W = U Lambda^-1/2, so a_t = |W'(x_t - m)|^2
        return self

    def patch_scores(self, x):
        """(cells,) squared Mahalanobis distances of the tokens x of one test image to the support mean"""
        w = ((torch.from_numpy(np.asarray(x, np.float64)) - self.mean) @ self.whiten).float()
        return w.square().sum(1)

    def predict(self, image):
        """anomaly map (resolution x resolution, float32) and image score of one test image"""
        a = self.patch_scores(self.tokens(_open(image))).numpy().reshape(self.grid, self.grid)
        return anomaly_map(a, self.resolution)


def anomaly_map(patch_scores, resolution):
    """upsample and smooth the grid of patch scores; image score = mean of the top 1 % of the map"""
    m = cv2.resize(patch_scores.astype(np.float32), (resolution, resolution), interpolation=cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(m, (3, 3), 4.0)
    flat = m.ravel(); k = max(1, int(len(flat) * TOP_FRACTION))
    return m, float(np.mean(flat[np.argpartition(flat, -k)[-k:]]))


def _open(image):
    return image.convert("RGB") if isinstance(image, Image.Image) else Image.open(image).convert("RGB")


def main():
    ap = argparse.ArgumentParser(description="MPAD: score test images against one or a few good images.")
    ap.add_argument("--support", nargs="+", required=True, help="good image(s) of the product")
    ap.add_argument("--test", nargs="+", required=True, help="image(s) to inspect")
    ap.add_argument("--out", help="folder for the anomaly maps (<name>_map.npy and <name>_overlay.png)")
    ap.add_argument("--no-rotation", action="store_true", help="do not add rotated copies of the support images")
    ap.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    a = ap.parse_args()
    model = MPAD(a.device).fit(a.support, rotate=not a.no_rotation)
    results = [(p,) + model.predict(p) for p in a.test]
    for p, _, score in results:
        print(f"{score:.4f}\t{p}")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        lo = min(float(m.min()) for _, m, _ in results); hi = max(float(m.max()) for _, m, _ in results)
        for p, m, _ in results:                                    # one colour scale for all images of this call
            name = os.path.join(a.out, os.path.splitext(os.path.basename(p))[0])
            np.save(name + "_map.npy", m)
            heat = cv2.applyColorMap(np.uint8(255 * (m - lo) / max(hi - lo, 1e-12)), cv2.COLORMAP_JET)
            im = cv2.cvtColor(np.asarray(_open(p).resize((m.shape[1], m.shape[0]))), cv2.COLOR_RGB2BGR)
            cv2.imwrite(name + "_overlay.png", cv2.addWeighted(im, 0.5, heat, 0.5, 0))


if __name__ == "__main__":
    main()
