# Reproducing the results

These scripts reproduce the benchmark numbers of MPAD with the model in `../mpad.py`.

| File | Purpose |
|---|---|
| `benchmark.py` | Few-shot evaluation on MVTec AD and VisA (main results and ablations) |
| `time_cpu.py` | Median CPU time per test image |
| `support_splits.json` | Support images of seeds 42–46: the first *k* images of each list form the *k*-shot set |

## Setup

```bash
pip install torch transformers numpy opencv-python pillow scikit-learn scipy pandas tqdm
git clone https://github.com/CLendering/SubspaceAD   # only its compute_aupro is used
```

Datasets: [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) in its original layout, and
[VisA](https://github.com/amazon-science/spot-diff) converted to the one-class PyTorch layout
(`<category>/{train,test}/{good,bad}`, `<category>/ground_truth/bad`). Neither dataset is included here.

All commands below are run from the repository root and share these arguments:

```bash
COMMON="--data mvtec_ad=/data/mvtec --data visa=/data/VisA_pytorch/1cls --subspacead /path/to/SubspaceAD"
```

## Main results (1, 2 and 4 shots)

```bash
python experiments/benchmark.py $COMMON --out runs/main
```

`runs/main/summary.json` holds the mean over categories and seeds, the per-category means and the standard
deviation across seeds for each dataset and number of shots.

## Ablations (one shot)

```bash
# scoring rule: full Mahalanobis, diagonal covariance, squared Euclidean distance
python experiments/benchmark.py $COMMON --shots 1 --scoring full diagonal euclidean --out runs/scoring

# layer: every block of DINOv2-G
for b in $(seq 1 40); do
  python experiments/benchmark.py $COMMON --shots 1 --block $b --out runs/layers/block$b
done

# backbone scale: blocks at about the same relative depth as block 29 of 40
python experiments/benchmark.py $COMMON --shots 1 --backbone facebook/dinov2-with-registers-small --block 9  --out runs/backbone_s
python experiments/benchmark.py $COMMON --shots 1 --backbone facebook/dinov2-with-registers-base  --block 9  --out runs/backbone_b
python experiments/benchmark.py $COMMON --shots 1 --backbone facebook/dinov2-with-registers-large --block 17 --out runs/backbone_l

# support rotations and input resolution
python experiments/benchmark.py $COMMON --shots 1 --no-rotation --out runs/no_rotation
python experiments/benchmark.py $COMMON --shots 1 --resolution 560 --out runs/560px
```

The MVTec AD category `transistor` is always fitted without rotations. Finished results are skipped, so an
interrupted run can be restarted with the same command; `--category` and `--seeds` restrict a run.

## Run time

```bash
python experiments/time_cpu.py --support /data/mvtec/bottle/train/good/037.png --test \
    /data/mvtec/bottle/test/broken_large/000.png /data/mvtec/cable/test/bent_wire/000.png \
    /data/mvtec/screw/test/good/000.png /data/mvtec/carpet/test/color/000.png \
    /data/VisA_pytorch/1cls/pcb1/test/bad/000.JPG /data/VisA_pytorch/1cls/macaroni1/test/bad/000.JPG
```

Add `--backbone ... --block ...` as above to time a smaller backbone.
