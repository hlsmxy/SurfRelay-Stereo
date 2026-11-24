"""Predict a disparity map from one rectified RGB stereo pair."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="FP32 disparity array (.npy)")
    parser.add_argument("--las2-source", type=Path, default=Path("LiteAnyStereo"))
    parser.add_argument("--seed", type=int, choices=(20261027, 20261028, 20261029), default=20261027)
    parser.add_argument("--target", choices=("residual", "absolute"), default="residual")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npy":
        parser.error("--output must end in .npy")
    from surfrelay.model import load_predictor

    predict = load_predictor(args.las2_source, args.seed, args.target)
    with Image.open(args.left) as left, Image.open(args.right) as right:
        disparity = predict(np.asarray(left.convert("RGB")), np.asarray(right.convert("RGB")))
    with args.output.open("wb") as out:
        np.save(out, disparity, allow_pickle=False)


if __name__ == "__main__":
    main()
