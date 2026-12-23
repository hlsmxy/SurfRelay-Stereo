"""Evaluate the original half-resolution DrivingStereo images without resizing."""

import argparse
import hashlib
from functools import cache
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from surfrelay.metrics import exclusions, frame_ids, summarize, write_rows
from surfrelay.model import SEEDS, add_model_arguments, load_predictor


def image_index(roots, extensions):
    files = {}
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Not a directory: {root}")
        for path in root.rglob("*"):
            if path.suffix.lower() in extensions and path.is_file():
                if path.stem in files:
                    raise ValueError(f"Duplicate frame {path.stem} under {root}")
                files[path.stem] = path
    if not files:
        raise ValueError(f"No images under {roots}")
    return files


@cache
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


def measure(prediction, gt, fb, *, excluded_yx=None):
    if prediction.shape != gt.shape or not np.isfinite(prediction).all():
        raise ValueError("Expected finite disparities on the ground-truth image grid")
    valid = np.isfinite(gt) & (gt > 0)
    truth = gt[valid].astype(np.float64)
    pred = prediction[valid].astype(np.float64)
    error = np.abs(pred - truth)
    depth = fb / truth
    far = (depth >= 40) & (depth <= 80)
    if excluded_yx is not None:
        coords = np.asarray(excluded_yx).reshape(-1, 2).T
        index = np.ravel_multi_index(coords, gt.shape)
        pos = np.searchsorted(np.flatnonzero(valid), index)
        if not valid[tuple(coords)].all() or not far[pos].all():
            raise ValueError("Common-mask pixel must be a valid far label")
        far[pos] = False
    supported = far & (pred > 0)
    return dict(
        pixels=truth.size,
        d1_bad=int(((error > 3) & (error > 0.05 * truth)).sum()),
        abs_error_px=error.sum(),
        out3_bad=int((error > 3).sum()),
        far_pixels=int(far.sum()),
        far_invalid=int((far & ~supported).sum()),
        far_error_m=np.abs(fb / pred[supported] - depth[supported]).sum(),
    )


def evaluate(predict, left, right, disparity, calibrations, *, mask):
    rows = []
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
        counts = measure(prediction, gt, fb, excluded_yx=mask.get(frame))
        digest = hashlib.sha256(prediction.tobytes()).hexdigest()
        rows.append(dict(frame=frame, prediction_sha256=digest, **counts))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("left", "right", "disparity"):
        parser.add_argument(f"--{name}", type=Path, nargs="+", required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--split", choices=("Test7751", "Weather2000"))
    parser.add_argument(
        "--common-mask", action="store_true", help="Apply the archived far-depth exclusions"
    )
    parser.add_argument("--output", type=Path, help="Optional per-frame CSV")
    add_model_arguments(parser, all_seeds=True)
    args = parser.parse_args()
    if args.common_mask and not args.split:
        parser.error("--common-mask requires a named --split")
    if args.output and args.output.suffix.lower() != ".csv":
        parser.error("--output must end in .csv")
    rgb = {".png", ".jpg", ".jpeg"}
    left = image_index(args.left, rgb)
    right = image_index(args.right, rgb)
    disparity = image_index(args.disparity, {".png"})
    if args.split:
        ids = frame_ids(args.split)
        missing = set(ids) - (left.keys() & right.keys() & disparity.keys())
        if missing:
            raise ValueError(f"{len(missing)} incomplete pairs, starting with {min(missing)}")
        left = {frame: left[frame] for frame in ids}
    elif left.keys() != right.keys() or left.keys() != disparity.keys():
        raise ValueError("Left, right and disparity frame IDs must match")
    split = (args.split or "Custom") + (" common" if args.common_mask else "")
    mask = exclusions(args.split) if args.common_mask else {}
    results, rows = [], []
    print(f"{args.model} {args.target} {args.backend}: {len(left)} stereo pairs", flush=True)
    for seed in SEEDS if args.seed is None else (args.seed,):
        predict = load_predictor(
            args.las2_source, seed, args.target, model=args.model, backend=args.backend
        )
        frames = evaluate(predict, left, right, disparity, args.calibration, mask=mask)
        del predict
        scores = summarize(frames, args.split or "Test7751")
        if scores["D1 (%)"] is None or not any(r["far_pixels"] for r in frames):
            raise ValueError("Missing disparity or far depth labels")
        print(split, seed, scores, flush=True)
        results.append(scores)
        if args.output:
            rows.extend(
                dict(model=args.model, target=args.target, seed=seed, split=split, **r)
                for r in frames
            )
    if len(results) > 1:
        for key in results[0]:
            values = [s[key] for s in results]
            print(f"Mean {key}: {mean(values) if None not in values else 'Undefined'}")
    if args.output:
        write_rows(args.output, rows)


if __name__ == "__main__":
    main()
