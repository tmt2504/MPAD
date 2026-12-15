#!/usr/bin/env python3
"""Few-shot benchmark of MPAD on MVTec AD and VisA.

For every category, the test tokens are extracted once and scored against every requested support set
(seed x shots). Support images come from support_splits.json (seeds 42-46; the first k images of each list
form the k-shot set). The anomaly maps are evaluated at the input resolution (672 x 672 by default):

  image AUROC  roc_auc_score over the image scores (mean of the top 1 % of each map)
  pixel AUROC  roc_auc_score over all pixels of all test images of the category
  AU-PRO       compute_aupro of the SubspaceAD evaluation code (FPR limit 0.3, 300 thresholds, 8-connectivity)

The ground-truth masks are resized to the map size with nearest-neighbour interpolation.

Examples (run from the repository root):

  # main results, 1 / 2 / 4 shots
  python experiments/benchmark.py --data mvtec_ad=/data/mvtec --data visa=/data/VisA_pytorch/1cls \
      --subspacead /path/to/SubspaceAD --out runs/main

  # scoring-rule ablation, one shot
  python experiments/benchmark.py ... --shots 1 --scoring full diagonal euclidean --out runs/scoring

  # one block of DINOv2-G, a smaller backbone, no support rotations, another input resolution
  python experiments/benchmark.py ... --shots 1 --block 31 --out runs/block31
  python experiments/benchmark.py ... --shots 1 --backbone facebook/dinov2-with-registers-large --block 17 --out runs/L17
  python experiments/benchmark.py ... --shots 1 --no-rotation --out runs/no_rotation
  python experiments/benchmark.py ... --shots 1 --resolution 560 --out runs/560px

Results: one JSON file per category, seed, shots and scoring rule in --out, and summary.json with the means
over categories and seeds, the per-category means and the standard deviation across seeds.
"""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mpad import ANGLES, BACKBONE, BLOCK, MPAD, RESOLUTION, anomaly_map  # noqa: E402

SPLITS = Path(__file__).with_name("support_splits.json")
SEEDS = (42, 43, 44, 45, 46)
SHOTS = (1, 2, 4)
SCORING = ("full", "diagonal", "euclidean")
NO_ROTATION = {"mvtec_ad": ("transistor",)}            # orientation matters for this category
EXTENSION = {"mvtec_ad": "png", "visa": "JPG"}
METRICS = ("I", "P", "PRO")


def test_set(dataset, root):
    """sorted test image paths, labels (1 = defective) and ground-truth mask paths (None for normal images)"""
    paths = sorted(root.glob(f"test/*/*.{EXTENSION[dataset]}"))
    labels = np.array([int(p.parent.name != "good") for p in paths])
    if dataset == "mvtec_ad":
        masks = [root / "ground_truth" / p.parent.name / f"{p.stem}_mask.png" for p in paths]
    else:
        masks = [root / "ground_truth" / "bad" / f"{p.stem}.png" if p.parent.name == "bad" else None for p in paths]
    return paths, labels, [m if m is not None and m.is_file() else None for m in masks]


def load_masks(paths, size):
    out = []
    for path in paths:
        if path is None:
            out.append(np.zeros((size, size), np.uint8))
        else:
            with Image.open(path) as mask:
                out.append((np.asarray(mask.convert("L").resize((size, size), Image.NEAREST)) > 0).astype(np.uint8))
    return out


def statistics(model, image, angles):
    """float64 sum, sum of outer products and count of the tokens of one support image and its rotations"""
    s = xtx = None; n = 0
    for angle in (None,) + tuple(angles):
        view = image if angle is None else image.rotate(angle, Image.NEAREST, False, None, fillcolor=(0, 0, 0))
        x = torch.from_numpy(model.tokens(view)).double()
        s = x.sum(0) if s is None else s + x.sum(0)
        xtx = x.T @ x if xtx is None else xtx + x.T @ x
        n += len(x)
    return s, xtx, n


def fit(model, stats):
    """mean, whitening matrix W = U Lambda^-1/2 and covariance diagonal of pooled support statistics"""
    s, xtx, n = (sum(parts[i] for parts in stats) for i in range(3))
    model.fit_statistics(s, xtx, n)
    m = model.mean
    covariance = (xtx - torch.outer(m, s) - torch.outer(s, m) + n * torch.outer(m, m)) / max(n - 1, 1)
    return m.clone(), model.whiten.clone(), covariance.diag()


def score(tokens, fitted, rule):
    """(cells,) float32 patch scores of one test image under one scoring rule"""
    mean, whiten, variance = fitted
    centred = torch.from_numpy(np.asarray(tokens, np.float64)) - mean
    if rule == "full":                       # squared Mahalanobis distance (MPAD)
        z = centred @ whiten
    elif rule == "diagonal":                 # covariance without its off-diagonal terms
        z = centred * variance.rsqrt()
    else:                                    # squared Euclidean distance to the mean
        z = centred
    return z.float().square().sum(1).numpy()


def evaluate(grids, labels, masks, resolution, compute_aupro):
    maps, image_scores = zip(*(anomaly_map(g, resolution) for g in grids))
    pixels = np.concatenate([m.ravel() for m in masks])
    return {
        "I": 100 * roc_auc_score(labels, image_scores),
        "P": 100 * roc_auc_score(pixels, np.concatenate([m.ravel() for m in maps])),
        "PRO": 100 * compute_aupro(list(maps), masks, fpr_limit=0.3, num_thresholds=300, connectivity=8),
    }


def result_path(out, dataset, category, seed, shots, rule):
    return out / dataset / f"{category}_s{seed}_k{shots}_{rule}.json"


def run_category(model, args, dataset, category, compute_aupro):
    root = args.data[dataset] / category
    splits = json.loads(SPLITS.read_text())[dataset][category]
    tasks = [(seed, shots) for seed in args.seeds for shots in args.shots
             if not all(result_path(args.out, dataset, category, seed, shots, r).is_file() for r in args.scoring)]
    if not tasks:
        return
    started = perf_counter()
    rotate = not args.no_rotation and category not in NO_ROTATION.get(dataset, ())
    support_paths = list(dict.fromkeys(p for seed, shots in tasks for p in splits[str(seed)][:shots]))
    stats = {}
    for path in support_paths:
        with Image.open(root / path) as image:
            stats[path] = statistics(model, image.convert("RGB"), ANGLES if rotate else ())
    fitted = {(seed, shots): fit(model, [stats[p] for p in splits[str(seed)][:shots]]) for seed, shots in tasks}
    del stats
    print(f"{dataset}/{category}: {len(support_paths)} support images fitted", flush=True)

    paths, labels, mask_paths = test_set(dataset, root)
    grids = {(task, rule): np.empty((len(paths), model.grid, model.grid), np.float32)
             for task in tasks for rule in args.scoring}
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            tokens = model.tokens(image.convert("RGB"))
        for task, params in fitted.items():
            for rule in args.scoring:
                grids[task, rule][index] = score(tokens, params, rule).reshape(model.grid, model.grid)
    masks = load_masks(mask_paths, model.resolution)

    for seed, shots in tasks:
        for rule in args.scoring:
            metrics = evaluate(grids.pop(((seed, shots), rule)), labels, masks, model.resolution, compute_aupro)
            record = {
                "dataset": dataset, "category": category, "seed": seed, "shots": shots, "scoring": rule,
                "backbone": args.backbone, "block": args.block, "resolution": args.resolution, "rotations": rotate,
                "support": splits[str(seed)][:shots], "test_images": len(paths), "metrics": metrics,
            }
            destination = result_path(args.out, dataset, category, seed, shots, rule)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(record, indent=2) + "\n")
            print(f"{dataset}/{category} seed {seed} k={shots} {rule}: "
                  + " / ".join(f"{metrics[m]:.2f}" for m in METRICS), flush=True)
    print(f"{dataset}/{category}: {perf_counter() - started:.0f} s", flush=True)


def summarize(out):
    """means over categories and seeds, per-category means, and the standard deviation across seeds"""
    rows = [json.loads(p.read_text()) for p in sorted(out.glob("*/*.json"))]
    summary = {}
    for key in sorted({(r["dataset"], r["shots"], r["scoring"]) for r in rows}):
        group = [r for r in rows if (r["dataset"], r["shots"], r["scoring"]) == key]
        categories = sorted({r["category"] for r in group})
        seeds = sorted({r["seed"] for r in group})
        per_seed = [[r for r in group if r["seed"] == s] for s in seeds]
        summary["{}_k{}_{}".format(*key)] = {
            "runs": len(group),
            "mean": {m: float(np.mean([r["metrics"][m] for r in group])) for m in METRICS},
            "std_across_seeds": {m: float(np.std([np.mean([r["metrics"][m] for r in rs]) for rs in per_seed], ddof=1))
                                 if len(seeds) > 1 else None for m in METRICS},
            "per_category": {c: {m: float(np.mean([r["metrics"][m] for r in group if r["category"] == c]))
                                 for m in METRICS} for c in categories},
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, entry in summary.items():
        print(f"{name} ({entry['runs']} runs): " + " / ".join(f"{entry['mean'][m]:.2f}" for m in METRICS))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", action="append", required=True, metavar="DATASET=PATH",
                    help="dataset root, e.g. mvtec_ad=/data/mvtec or visa=/data/VisA_pytorch/1cls; repeat for both")
    ap.add_argument("--subspacead", type=Path, required=True,
                    help="checkout of github.com/CLendering/SubspaceAD (only its compute_aupro is used)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--category", nargs="+", help="only these categories")
    ap.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    ap.add_argument("--shots", type=int, nargs="+", choices=SHOTS, default=SHOTS)
    ap.add_argument("--scoring", nargs="+", choices=SCORING, default=("full",))
    ap.add_argument("--backbone", default=BACKBONE)
    ap.add_argument("--block", type=int, default=BLOCK)
    ap.add_argument("--resolution", type=int, default=RESOLUTION)
    ap.add_argument("--no-rotation", action="store_true", help="fit on the support images only")
    ap.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    args = ap.parse_args()
    args.data = {k: Path(v) for k, v in (item.split("=", 1) for item in args.data)}
    if not set(args.data) <= set(EXTENSION):
        ap.error(f"datasets must be among {sorted(EXTENSION)}")

    root = args.subspacead.resolve()
    sys.path[:0] = [str(root), str(root / "src")]       # SubspaceAD imports both src.subspacead and subspacead
    from main import compute_aupro  # SubspaceAD's main.py

    model = MPAD(args.device, args.backbone, args.resolution, args.block)
    for dataset, root in args.data.items():
        for category in sorted(json.loads(SPLITS.read_text())[dataset]):
            if args.category and category not in args.category:
                continue
            if not (root / category).is_dir():
                raise FileNotFoundError(root / category)
            run_category(model, args, dataset, category, compute_aupro)
    summarize(args.out)


if __name__ == "__main__":
    main()
