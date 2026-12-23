"""Check release files and optionally compare fresh evaluation CSVs, using only Python."""

import argparse
import csv
import gzip
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from surfrelay.checkpoints import MODELS, SEEDS, WEIGHTS, verified_weight
from surfrelay.metrics import RAIN_FRAME, SIZES, WEATHER, frame_ids, summarize

RESULTS = Path(__file__).resolve().parent / "results"


def check_weights():
    for model in MODELS:
        for seed in SEEDS:
            verified_weight(WEIGHTS / f"{model}-{seed}.pth")
        verified_weight(WEIGHTS / f"{model}-{SEEDS[0]}.onnx")


def load_archive():
    ids = {split: set(frame_ids(split)) for split in SIZES}
    kitti = set(frame_ids("Train128")) | ids["Dev24"] | ids["KITTI48"]
    if kitti != {f"{i:06d}" for i in range(200)}:
        raise ValueError("KITTI 2015 IDs must partition all 200 training frames")
    groups = {(m, s, split): {} for m in MODELS for s in SEEDS for split in SIZES}
    with gzip.open(RESULTS / "per-frame.csv.gz", "rt", encoding="ascii", newline="") as f:
        for row in csv.DictReader(f):
            key = row["model"].lower(), int(row["seed"]), row["split"]
            frame = row["frame"]
            if key not in groups or frame in groups[key]:
                raise ValueError(f"Unexpected or repeated row: {key} {frame}")
            if key[2] != "Dev24" and not re.fullmatch("[a-f0-9]{64}", row["prediction_sha256"]):
                raise ValueError(f"Invalid prediction digest: {key} {frame}")
            groups[key][frame] = row
    for key, rows in groups.items():
        if rows.keys() != ids[key[2]]:
            raise ValueError(f"Frame coverage differs for {key}")
    return groups


def common_mask(rows, exclusion):
    # Only the far-depth totals change. An invalid label contributed no finite error.
    base = rows[RAIN_FRAME]
    updated = dict(
        base,
        far_pixels=int(base["far_pixels"]) - 1,
        far_invalid=int(base["far_invalid"]) - int(exclusion["far_invalid"]),
        far_error_m=float(base["far_error_m"]) - float(exclusion["far_error_m"]),
    )
    return {**rows, RAIN_FRAME: updated}


def aggregate(groups):
    scores = {}
    for (model, seed, split), rows in groups.items():
        scores[model, seed, split] = summarize(rows.values(), split)
        if split == "KITTI48":
            combined = list(rows.values()) + list(groups[model, seed, "Dev24"].values())
            scores[model, seed, "FullVal72"] = summarize(combined, "FullVal72")
        if split in ("Test7751", "Weather2000"):
            sequences = defaultdict(list)
            for frame, row in rows.items():
                seq = frame.split("_", 1)[0]
                sequences[WEATHER[seq] if split == "Weather2000" else seq].append(row)
            for name, subset in sequences.items():
                scores[model, seed, name] = summarize(subset, split)
    with (RESULTS / "weather-exclusion.csv").open(encoding="ascii", newline="") as f:
        for exclusion in csv.DictReader(f):
            model, seed = exclusion["model"].lower(), int(exclusion["seed"])
            rows = common_mask(groups[model, seed, "Weather2000"], exclusion)
            groups[model, seed, "Weather2000 common"] = rows
            rainy = [row for frame, row in rows.items() if frame.startswith(RAIN_FRAME[:19])]
            for name, subset in (("Weather2000 common", rows.values()), ("rainy common", rainy)):
                metric = "40-80 m MAE (m)"
                scores[model, seed, name] = {metric: summarize(subset, "Weather2000")[metric]}
    return scores


def matches(value, expected):
    if value is None or expected == "Undefined":
        return value is None and expected == "Undefined"
    return math.isclose(float(value), float(expected), rel_tol=1e-10, abs_tol=1e-10)


def check_scores(scores):
    expected = {(m, split, metric) for (m, s, split), values in scores.items() for metric in values}
    count = len(expected)
    with (RESULTS / "per-seed.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            model, split, metric = row["Model"].lower(), row["Set"], row["Metric"]
            if model not in MODELS:
                continue
            expected.remove((model, split, metric))
            values = [scores[model, seed, split][metric] for seed in SEEDS]
            avg, sd = (None, None) if None in values else (mean(values), stdev(values))
            for field, value in zip((*SEEDS, "Mean", "Sample SD"), (*values, avg, sd), strict=True):
                if not matches(value, row[str(field)]):
                    raise ValueError(f"Mismatch: {model} {split} {metric} {field}: {value}")
    if expected:
        raise ValueError(f"Missing summary rows: {expected}")
    return count


def check_predictions(path, groups):
    seen = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["model"].lower(), int(row["seed"]), row["split"]
            frame = row["frame"]
            if row["target"] != "residual" or key not in groups or frame in seen[key]:
                raise ValueError(f"Unknown target, split or duplicate: {key} {frame}")
            reference = groups[key][frame]
            for field, value in reference.items():
                if value == "" or field in ("model", "seed", "split", "frame"):
                    continue
                if field == "prediction_sha256":
                    ok = row[field] == value
                else:
                    ok = matches(row[field], value)
                if not ok:
                    raise ValueError(f"Mismatch: {key} {frame} {field}")
            seen[key].add(frame)
    if not seen or any(ids != groups[key].keys() for key, ids in seen.items()):
        raise ValueError(f"Incomplete predictions: {path}")
    return sum(map(len, seen.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", nargs="+", type=Path, default=[], help="Evaluation CSVs")
    args = parser.parse_args()
    check_weights()
    groups = load_archive()
    total = sum(map(len, groups.values()))
    scores = check_scores(aggregate(groups))
    print(f"Verified 6 checkpoints, 2 ONNX exports, {total:,} frame records, {scores} metric rows")
    for path in args.predictions:
        print(f"Matched {check_predictions(path, groups)} frame records in {path}")


if __name__ == "__main__":
    main()
