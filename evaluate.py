"""Evaluate D1 and 40–80 m depth MAE on DrivingStereo half-resolution test images."""

import argparse
from pathlib import Path
from functools import lru_cache

import numpy as np
from PIL import Image


def image_index(root, extensions):
    files = {}
    for path in root.rglob("*"):
        if path.suffix.lower() in extensions and path.is_file():
            if path.stem in files:
                raise ValueError(f"Duplicate frame {path.stem} under {root}")
            files[path.stem] = path
    if not files:
        raise ValueError(f"No images under {root}")
    return files


@lru_cache(maxsize=None)
def calibration(path):
    fields = {}
    needed = {"P_rect_101", "P_rect_103", "T_101", "T_103", "S_rect_101"}
    for line in path.read_text().splitlines():
        key, _, values = line.partition(":")
        if key in needed:
            fields[key] = np.fromstring(values, sep=" ")
    left = fields["P_rect_101"].reshape(3, 4)
    right = fields["P_rect_103"].reshape(3, 4)
    if not np.allclose(left[:, :3], right[:, :3], atol=1e-5):
        raise ValueError(f"Mismatched rectified intrinsics in {path}")
    baseline = np.linalg.norm(fields["T_103"] - fields["T_101"])
    fb = float(left[0, 0] * baseline)
    if not np.isfinite(fb) or fb <= 0:
        raise ValueError(f"Invalid focal length or baseline in {path}")
    return fb, tuple(fields["S_rect_101"].astype(int))


def frame_counts(prediction, gt, fb):
    if prediction.shape != gt.shape or not np.isfinite(prediction).all():
        raise ValueError("Expected finite disparities on the ground-truth image grid")
    valid = np.isfinite(gt) & (gt > 0)
    truth = gt[valid].astype(np.float64)
    pred = prediction[valid].astype(np.float64)
    error = np.abs(pred - truth)
    outliers = np.count_nonzero((error > 3) & (error > 0.05 * truth))
    depth = fb / truth
    far = (depth >= 40) & (depth <= 80)
    supported = far & (pred > 0)
    depth_error = np.abs(fb / pred[supported] - depth[supported]).sum()
    return truth.size, outliers, far.sum(), (far & ~supported).sum(), depth_error


def evaluate(predict, left, right, disparity, calibrations):
    pixels = outliers = far_pixels = invalid_far = 0
    error_sum = 0.0
    for frame in sorted(left):
        with Image.open(left[frame]) as a, Image.open(right[frame]) as b:
            prediction = predict(np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB")))
        with Image.open(disparity[frame]) as image:
            encoded = np.asarray(image)
        if encoded.ndim != 2 or encoded.dtype.kind not in "ui" or encoded.dtype.itemsize < 2:
            raise ValueError(f"Expected 16-bit disparity PNG for {frame}")
        gt = encoded.astype(np.float32) / 256.0
        fb, size = calibration(calibrations / (frame.split("_", 1)[0] + ".txt"))
        if size != (gt.shape[1], gt.shape[0]):
            raise ValueError(f"Calibration dimensions differ for {frame}")
        count, bad, far, invalid, total_error = frame_counts(prediction, gt, fb)
        pixels += count
        outliers += bad
        far_pixels += far
        invalid_far += invalid
        error_sum += total_error
    if not pixels or not far_pixels:
        raise ValueError("No labels for one or both requested metrics")
    far_mae = np.nan if invalid_far else error_sum / far_pixels
    return 100.0 * outliers / pixels, far_mae, invalid_far


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("left", "right", "disparity", "calibration"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--las2-source", type=Path, default=Path("LiteAnyStereo"))
    parser.add_argument("--target", choices=("residual", "absolute"), default="residual")
    parser.add_argument("--seed", type=int, choices=(20261027, 20261028, 20261029))
    args = parser.parse_args()
    rgb = {".png", ".jpg", ".jpeg"}
    left = image_index(args.left, rgb)
    right = image_index(args.right, rgb)
    disparity = image_index(args.disparity, {".png"})
    if left.keys() != right.keys() or left.keys() != disparity.keys():
        raise ValueError("Left, right and disparity frame IDs must match")
    from surfrelay.model import SEEDS, load_predictor

    results = []
    print(f"{len(left)} stereo pairs", flush=True)
    for seed in (SEEDS if args.seed is None else (args.seed,)):
        predict = load_predictor(args.las2_source, seed, args.target)
        d1, mae, invalid = evaluate(predict, left, right, disparity, args.calibration)
        print(f"{seed}  D1 {d1:.6f}%  40–80 m MAE {mae:.6f} m  invalid far pixels {invalid}", flush=True)
        results.append((d1, mae))
        del predict
    if len(results) > 1:
        d1, mae = np.mean(results, axis=0)
        print(f"Mean  D1 {d1:.3f}%  40–80 m MAE {mae:.3f} m")


if __name__ == "__main__":
    main()
