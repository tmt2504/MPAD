# MPAD: Mahalanobis Patch Anomaly Detection

MPAD is a training-free method for few-shot industrial anomaly detection and
localisation. It extracts patch features from a frozen DINOv2-G model and fits
one mean and one full covariance matrix per product category from a few normal
support images. Each test patch is scored by its squared Mahalanobis distance
to the mean. The patch scores form an anomaly map, and the mean of the highest
1% of the map values gives the image score.

The method is implemented in a single file, `mpad.py`.

Online demo: [huggingface.co/spaces/tmt2504/MPAD](https://huggingface.co/spaces/tmt2504/MPAD).

## Method

1. **Features.** Each image is resized to 672 × 672 pixels and passed through
   DINOv2-G/14 up to block 29 of its 40 blocks. The patch tokens form a 48 × 48
   grid of 1,536-dimensional features.
2. **Support statistics.** The tokens of the support images and of 35 rotations
   of each image (10° to 350° in steps of 10°) are pooled over all grid
   positions. Their mean *m* and sample covariance *Σ* are computed in 64-bit
   precision.
3. **Patch score.** With the eigendecomposition *Σ = UΛUᵀ*, each test token *x*
   receives the score

   ```math
   a = (x - m)^\top \Sigma^{-1} (x - m) = \lVert W^\top (x - m) \rVert_2^2,
   \qquad W = U \Lambda^{-1/2}.
   ```

4. **Anomaly map and image score.** The 48 × 48 patch scores are upsampled
   bilinearly to 672 × 672 pixels and smoothed with a 3 × 3 Gaussian filter
   with σ = 4. The image score is the mean of the highest 1% of the map values.

For each category, MPAD keeps only the mean and the 1,536 × 1,536 whitening
matrix, so the model size does not depend on the number of support images.

## Results

Image AUROC / pixel AUROC / AU-PRO (%) of MPAD. Each entry is the mean over
five support seeds (42–46), with equal weight per category. The
anomaly maps are evaluated at 672 × 672 pixels with the evaluation code of
[SubspaceAD](https://github.com/CLendering/SubspaceAD), which is not included
in this repository.

| Shots | MVTec AD | VisA |
|:---:|:---:|:---:|
| 1 | 97.6 / 97.4 / 94.4 | 93.2 / 98.1 / 95.0 |
| 2 | 98.0 / 97.6 / 94.8 | 93.9 / 98.2 / 95.3 |
| 4 | 98.2 / 97.7 / 94.9 | 94.7 / 98.3 / 95.4 |

## Installation

```bash
pip install torch transformers numpy opencv-python pillow
```

Tested with Python 3.14, PyTorch 2.9 and Transformers 5.17. On first use, the
`facebook/dinov2-with-registers-giant` checkpoint (about 4.5 GB) is downloaded
from the Hugging Face Hub.

## Usage

From the command line:

```bash
python mpad.py --support good_1.png good_2.png --test test_1.png test_2.png --out results/
```

The command prints the image score of each test image. With `--out`, it also
saves each 672 × 672 anomaly map as `<name>_map.npy` and an overlay as
`<name>_overlay.png`, with one colour scale for all test images of the call.
Add `--no-rotation` for products whose orientation matters; the results above
use it for the MVTec AD category `transistor`. The device is chosen
automatically, and `--device cuda`, `mps` or `cpu` overrides it.

From Python:

```python
from mpad import MPAD

model = MPAD().fit(["good_1.png", "good_2.png"])  # paths or PIL images; rotate=False for transistor
anomaly_map, image_score = model.predict("test_1.png")
```

Higher scores indicate more anomalous patches and images.

## Reproducing the results

The `experiments/` folder contains the benchmark on MVTec AD and VisA (main results and ablations), the CPU
timing script and the support images of seeds 42–46. See [experiments/README.md](experiments/README.md).
