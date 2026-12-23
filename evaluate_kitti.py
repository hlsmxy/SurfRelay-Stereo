"""Score a frozen checkpoint on labeled KITTI stereo pairs. No uploads."""

import argparse
import hashlib
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from surfrelay.metrics import frame_ids, summarize, write_rows
from surfrelay.model import SEEDS, add_model_arguments, load_predictor


def read_disparity(path):
    with Image.open(path) as image:
        encoded = np.array(image)
    if encoded.ndim != 2 or encoded.dtype.kind not in "ui" or encoded.dtype.itemsize < 2:
        raise ValueError(f"Expected a 16-bit label image: {path}")
    return encoded.astype(np.float32) / 256.0


def depth(disparity, p, q):
    # Rectified axial depth in the left camera, retaining both P[2,3] terms.
    x = np.arange(disparity.shape[1], dtype=np.float64)
    right = x - disparity
    num = (right * q[2, 3] - q[0, 3]) / q[0, 0] - (x * p[2, 3] - p[0, 3]) / p[0, 0]
    den = (x - p[0, 2]) / p[0, 0] - (right - q[0, 2]) / q[0, 0]
    return num / np.where(np.abs(den) > 1e-12, den, np.nan) + p[2, 3]


def measure(pred, gt, *, masks=None, cameras=None):
    if pred.shape != gt.shape or not np.isfinite(pred).all():
        raise ValueError("Prediction must be finite and on the original image grid")
    valid = gt > 0
    error = np.abs(pred.astype(np.float64) - gt)
    bad = valid & (error > 3) & (error > 0.05 * gt)
    row = dict(pixels=int(valid.sum()), d1_bad=int(bad.sum()), abs_error_px=error[valid].sum())
    if masks is None:
        row["out3_bad"] = int((valid & (error > 3)).sum())
        return row
    objects, nonoccluded = masks
    if objects.shape != gt.shape or nonoccluded.shape != gt.shape:
        raise ValueError("KITTI masks must match the label dimensions")
    for key, subset in (("fg", objects > 0), ("occ", nonoccluded == 0), ("small", gt < 10)):
        row[key + "_pixels"] = int((valid & subset).sum())
        row[key + "_bad"] = int((bad & subset).sum())
    truth = depth(gt.astype(np.float64), *cameras)
    estimate = depth(pred.astype(np.float64), *cameras)
    invalid = ~np.isfinite(estimate) | (estimate <= 0)
    delta = np.abs(np.where(invalid, 1000, np.minimum(estimate, 1000)) - truth)
    for name, lower in (("depth", 2), ("far", 40)):
        mask = valid & (truth >= lower) & (truth <= 80)
        row[name + "_pixels"] = int(mask.sum())
        row[name + "_error_m"] = delta[mask].sum()
        row[name + "_invalid"] = int((invalid & mask).sum())
    return row


def score_frame(root, frame, stereo2012, predict):
    name = frame + "_10.png"
    dirs = ("image_0", "image_1") if stereo2012 else ("image_2", "image_3")
    with Image.open(root / dirs[0] / name) as a, Image.open(root / dirs[1] / name) as b:
        pred = predict(np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB")))
    return score_prediction(root, frame, stereo2012, pred)


def score_prediction(root, frame, stereo2012, pred):
    name = frame + "_10.png"
    if stereo2012:
        counts = measure(pred, read_disparity(root / "disp_occ" / name))
    else:
        fields = {}
        for line in (root / "calib_cam_to_cam" / (frame + ".txt")).read_text().splitlines():
            key, _, values = line.partition(":")
            if key in ("P_rect_02", "P_rect_03"):
                fields[key] = np.fromstring(values, sep=" ").reshape(3, 4)
        with Image.open(root / "obj_map" / name) as obj:
            objects = np.array(obj)
        counts = measure(
            pred,
            read_disparity(root / "disp_occ_0" / name),
            masks=(objects, read_disparity(root / "disp_noc_0" / name)),
            cameras=(fields["P_rect_02"], fields["P_rect_03"]),
        )
    return dict(frame=frame, prediction_sha256=hashlib.sha256(pred.tobytes()).hexdigest(), **counts)


def evaluate(root, split, predict):
    stereo2012 = split == "KITTI2012"
    ids = frame_ids(split)
    # Consecutive frames of the same shape share one CUDA graph.
    sizes = {}
    for frame in ids:
        with Image.open(
            root / ("image_0" if stereo2012 else "image_2") / (frame + "_10.png")
        ) as im:
            sizes[frame] = im.size
    return [score_frame(root, frame, stereo2012, predict) for frame in sorted(ids, key=sizes.get)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory containing training/")
    parser.add_argument("--split", choices=("Dev24", "KITTI48", "KITTI2012"), required=True)
    parser.add_argument("--output", type=Path, help="Optional per-frame CSV")
    add_model_arguments(parser, all_seeds=True)
    args = parser.parse_args()
    if args.output and args.output.suffix.lower() != ".csv":
        parser.error("--output must end in .csv")
    rows, summaries = [], []
    for seed in SEEDS if args.seed is None else (args.seed,):
        predict = load_predictor(
            args.las2_source, seed, args.target, model=args.model, backend=args.backend
        )
        frames = evaluate(args.root / "training", args.split, predict)
        del predict
        scores = summarize(frames, args.split)
        print(args.model, args.target, args.split, seed, scores, flush=True)
        summaries.append(scores)
        rows.extend(
            dict(model=args.model, target=args.target, seed=seed, split=args.split, **r)
            for r in frames
        )
    if len(summaries) > 1:
        print("Mean", {k: mean(s[k] for s in summaries) for k in summaries[0]})
    if args.output:
        write_rows(args.output, rows)


if __name__ == "__main__":
    main()
