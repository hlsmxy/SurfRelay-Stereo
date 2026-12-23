"""Replay the Table IV RTX 4090 protocol on 24 labeled KITTI 2015 training pairs."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_kitti import score_prediction
from surfrelay.metrics import frame_ids, summarize, write_rows
from surfrelay.model import MODELS, SEEDS, load_predictor


def read_pairs(root, split="Dev24"):
    pairs = []
    for frame in frame_ids(split):
        name = frame + "_10.png"
        with Image.open(root / "image_2" / name) as a, Image.open(root / "image_3" / name) as b:
            pairs.append((frame, np.array(a.convert("RGB")), np.array(b.convert("RGB"))))
    return sorted(pairs, key=lambda item: item[1].shape)


def measure(predict, left, right, synchronize):
    ref = predict(left, right)
    snapshot = ref.copy()
    swapped = predict(right, left)
    if np.shares_memory(ref, swapped) or np.array_equal(ref, swapped):
        raise ValueError("Swapped input returned a stale or aliased output")
    np.testing.assert_array_equal(ref, snapshot)
    for _ in range(5):
        predict(left, right)
    samples = []
    for _ in range(5):
        synchronize()
        start = time.perf_counter_ns()
        pred = predict(left, right)
        synchronize()
        samples.append((time.perf_counter_ns() - start) / 1e6)
        np.testing.assert_array_equal(pred, snapshot)
    return snapshot, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory containing training/")
    parser.add_argument("--las2-source", type=Path, default=Path("LiteAnyStereo"))
    parser.add_argument("--model", choices=MODELS, default="surfrelay")
    parser.add_argument("--mode", choices=("graph", "eager"), default="graph")
    parser.add_argument("--stage", choices=("base", "local", "full"), default="full")
    parser.add_argument("--output", type=Path, help="Optional request CSV")
    args = parser.parse_args()
    if args.output and args.output.suffix.lower() != ".csv":
        parser.error("--output must end in .csv")
    if args.stage != "full" and args.model != "surfrelay-f":
        parser.error("Stage profiling requires --model surfrelay-f")
    os.environ.setdefault("CUDNN_CONV_WSCAP_DBG", "512")
    os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
    import torch

    root = args.root / "training"
    predict = load_predictor(
        args.las2_source,
        model=args.model,
        stage=args.stage,
        backend="aligned" if args.mode == "graph" else "aligned-eager",
    )
    rows, scores = [], []
    for frame, left, right in read_pairs(root):
        ref, samples = measure(predict, left, right, torch.cuda.synchronize)
        scores.append(score_prediction(root, frame, False, ref))
        for repeat, ms in enumerate(samples):
            rows.append(
                dict(
                    model=args.model,
                    stage=args.stage,
                    mode=args.mode,
                    seed=SEEDS[0],
                    frame=frame,
                    repeat=repeat,
                    ms=ms,
                )
            )
    print(torch.cuda.get_device_name(), torch.__version__, args.model, args.stage, args.mode)
    p50, p95 = np.percentile([r["ms"] for r in rows], [50, 95])
    print(
        f"{len(rows)} requests, p50 {p50:.3f} ms, p95 {p95:.3f} ms, 1000/p50 {1000 / p50:.1f} FPS"
    )
    print("Dev24 (timing path)", summarize(scores, "Dev24"))
    if args.output:
        write_rows(args.output, rows)


if __name__ == "__main__":
    main()
