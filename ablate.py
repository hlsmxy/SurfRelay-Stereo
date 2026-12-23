"""Evaluate Table V module additions, leave-one-out controls and defocus stress tests."""

import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from benchmark import read_pairs
from evaluate_kitti import score_prediction
from surfrelay.metrics import summarize, write_rows
from surfrelay.model import SEEDS, load_predictor

CONFIGS = {
    "main": dict(model="surfrelay"),
    "joint": dict(no_tail=True, stage="base", use_focus=False),
    "tail": dict(stage="base", use_focus=False),
    "focus": dict(stage="base"),
    "local": dict(stage="local"),
    "full": {},
    "no-tail": dict(no_tail=True),
    "no-local": dict(stage="propagation"),
    "blur-no-focus": dict(use_focus=False),
    "blur-focus": {},
}


def defocus(view):
    import torch
    from torch.nn import functional as F

    rgb = torch.from_numpy(view).permute(2, 0, 1)[None].float().cuda()
    axis = torch.arange(-2, 3, device="cuda", dtype=torch.float32)
    k = torch.exp(-0.5 * (axis / 1.2) ** 2)
    k = k / k.sum()
    weights = (k[:, None] * k[None, :]).view(1, 1, 5, 5).repeat(3, 1, 1, 1)
    blurred = F.conv2d(F.pad(rgb, (2, 2, 2, 2), mode="replicate"), weights, groups=3)
    return np.ascontiguousarray(
        blurred[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory containing training/")
    parser.add_argument("--las2-source", type=Path, default=Path("LiteAnyStereo"))
    parser.add_argument("--split", choices=("Dev24", "KITTI48"), required=True)
    parser.add_argument("--config", nargs="+", choices=CONFIGS, help="Default: all reported rows")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must end in .csv")
    configs = args.config or [k for k in CONFIGS if args.split == "Dev24" or k != "no-local"]
    root = args.root / "training"
    clean = read_pairs(root, args.split)
    blurred = None
    rows = []
    for config in configs:
        kwargs = CONFIGS[config].copy()
        model = kwargs.pop("model", "surfrelay-f")
        # Use the released fused path for Dev24. Replay the archived KITTI48 sweep
        # with the unmodified aggregation modules and fused F posterior moments.
        backend = (
            "aligned" if args.split == "Dev24" else ("cuda" if config == "main" else "ablation")
        )
        scores = []
        for seed in SEEDS:
            predict = load_predictor(args.las2_source, seed, model=model, backend=backend, **kwargs)
            pairs = clean
            if config.startswith("blur-"):
                if blurred is None:
                    blurred = [(fid, defocus(a), defocus(b)) for fid, a, b in clean]
                pairs = blurred
            measurements = [
                score_prediction(root, fid, False, predict(a, b)) for fid, a, b in pairs
            ]
            del predict
            scores.append(summarize(measurements, args.split))
        for metric in ("D1 (%)", "FG D1 (%)", "<10 px D1 (%)", "40-80 m MAE (m)"):
            values = [s[metric] for s in scores]
            rows.append(
                {
                    "split": args.split,
                    "config": config,
                    "metric": metric,
                    **dict(zip(SEEDS, values, strict=True)),
                    "mean": mean(values),
                    "sd": stdev(values),
                }
            )
        print(config, [round(r["mean"], 4) for r in rows[-4:]], flush=True)
    write_rows(args.output, rows)


if __name__ == "__main__":
    main()
