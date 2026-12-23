"""Predict a disparity map from one rectified RGB stereo pair."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from surfrelay.model import add_model_arguments, load_predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="FP32 disparity array (.npy)")
    add_model_arguments(parser, allow_onnx=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npy":
        parser.error("--output must end in .npy")
    predict = load_predictor(
        args.las2_source, args.seed, args.target, model=args.model, backend=args.backend
    )
    with Image.open(args.left) as left, Image.open(args.right) as right:
        disparity = predict(np.asarray(left.convert("RGB")), np.asarray(right.convert("RGB")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as out:
        np.save(out, disparity, allow_pickle=False)
    print(f"{args.model} {args.seed} {args.backend}: {disparity.shape} float32 -> {args.output}")


if __name__ == "__main__":
    main()
