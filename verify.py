"""Check release files and optionally compare fresh evaluation CSVs, using only Python."""

import argparse
import csv
import gzip
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, quantiles, stdev

from surfrelay.checkpoints import MODELS, SEEDS, WEIGHTS, verified_weight
from surfrelay.metrics import RAIN_FRAME, SIZES, WEATHER, exclusions, frame_ids, summarize

RESULTS = Path(__file__).resolve().parent / "results"


def check_weights():
    for seed in SEEDS:
        verified_weight(WEIGHTS / "ablations" / f"surfrelay-f-no-tail-{seed}.pth")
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


def add_common_masks(groups, split, filename):
    # The exclusion files store sums by frame, never individual ground truth disparities.
    mask = exclusions(split)
    expected = {(m, s, f) for m in MODELS for s in SEEDS for f in mask}
    for model in MODELS:
        for seed in SEEDS:
            groups[model, seed, split + " common"] = groups[model, seed, split].copy()
    with (RESULTS / filename).open(encoding="ascii", newline="") as f:
        for exclusion in csv.DictReader(f):
            model, seed = exclusion["model"].lower(), int(exclusion["seed"])
            frame = exclusion.get("frame", RAIN_FRAME)
            expected.remove((model, seed, frame))
            base = groups[model, seed, split][frame]
            count = int(exclusion.get("far_pixels", 1))
            if count != len(mask[frame]):
                raise ValueError(f"Wrong number of exclusions in {frame}")
            groups[model, seed, split + " common"][frame] = dict(
                base,
                far_pixels=int(base["far_pixels"]) - count,
                far_invalid=int(base["far_invalid"]) - int(exclusion.get("far_invalid", 0)),
                far_error_m=float(base["far_error_m"]) - float(exclusion["far_error_m"]),
            )
    if expected:
        raise ValueError(f"Incomplete {split} exclusions")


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
    add_common_masks(groups, "Weather2000", "weather-exclusion.csv")
    add_common_masks(groups, "Test7751", "test7751-exclusion.csv")
    for model in MODELS:
        for seed in SEEDS:
            rows = groups[model, seed, "Weather2000 common"]
            rainy = [row for frame, row in rows.items() if frame.startswith(RAIN_FRAME[:19])]
            for name, subset in (("Weather2000 common", rows.values()), ("rainy common", rainy)):
                metric = "40-80 m MAE (m)"
                scores[model, seed, name] = {metric: summarize(subset, "Weather2000")[metric]}
            test = groups[model, seed, "Test7751 common"].values()
            scores[model, seed, "Test7751 common"] = {metric: summarize(test, "Test7751")[metric]}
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


def table(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_timing():
    timings = defaultdict(dict)
    ids = set(frame_ids("Dev24"))
    for row in table("rtx4090-aligned-requests.csv"):
        key = row["model"], row["mode"]
        sample = row["frame"], int(row["repeat"])
        if sample in timings[key] or int(row["seed"]) != SEEDS[0]:
            raise ValueError(f"Duplicate or unexpected timing record: {key} {sample}")
        timings[key][sample] = float(row["ms"])
    expected = {(frame, rep) for frame in ids for rep in range(5)}
    if len(timings) != 14 or any(set(values) != expected for values in timings.values()):
        raise ValueError("Incomplete aligned timing samples")

    independent = {r["Model"]: r for r in table("rtx4090.csv")}
    jetson = {r["Model"]: r for r in table("jetson.csv")}
    rows = table("table-4-runtime.csv")
    if len({r["model"] for r in rows}) != 10:
        raise ValueError("Expected 10 Table IV systems")
    for row in rows:
        name = row["model"]
        board = jetson[name.removesuffix(" LRC").removesuffix(" GT")]
        for mode in ("eager", "graph"):
            samples = timings.get((name, mode))
            for q in [50] if mode == "eager" else [50, 95]:
                field = f"{mode.title()} p{q} ms"
                if samples:
                    # Inclusive interpolation matches the default numpy.percentile definition.
                    value = quantiles(samples.values(), n=100, method="inclusive")[q - 1]
                else:
                    value = float(independent[name][field])
                if f"{value:.3f}" != row[f"rtx_{mode}_p{q}_ms"]:
                    raise ValueError(f"RTX timing mismatch: {name} {field}")
                board_value = board[field]
                if board_value != "OOM":
                    board_value = f"{float(board_value):.2f}"
                if board_value != row[f"jetson_{mode}_p{q}_ms"]:
                    raise ValueError(f"Jetson timing mismatch: {name} {field}")
    field_times = defaultdict(list)
    for sample in table("road-requests.csv"):
        field_times[sample["frame"], sample["model"]].append(float(sample["ms"]))
    for row in table("road-scenes.csv"):
        values = field_times.pop((row["frame"], row["model"]))
        agreement = 100 * int(row["within_1px_count"]) / int(row["sift_pairs"])
        if (
            len(values) != 5
            or not matches(median(values), row["graph_p50_ms"])
            or not matches(agreement, row["within_1px_pct"])
        ):
            raise ValueError(f"Field measurement mismatch: {row['frame']} {row['model']}")
    if field_times:
        raise ValueError("Unmatched road request samples")


def check_paired(groups):
    rows = {r["frame"]: r for r in table("kitti48-by-frame.csv")}
    if rows.keys() != set(frame_ids("KITTI48")):
        raise ValueError("Expected all 48 confirmation frames")
    for key, num, den, scale, expected in (
        ("d1_pct", "d1_bad", "pixels", 100, 43),
        ("far_mae_m", "far_error_m", "far_pixels", 1, 48),
    ):
        wins = 0
        for frame, row in rows.items():
            values = []
            for model, prefix in zip(MODELS, ("main", "f"), strict=True):
                records = (groups[model, seed, "KITTI48"][frame] for seed in SEEDS)
                value = mean(scale * float(r[num]) / int(r[den]) for r in records)
                if not matches(value, row[prefix + "_" + key]):
                    raise ValueError(f"Frame mismatch: {frame} {model} {key}")
                values.append(value)
            delta = values[1] - values[0]
            if not matches(delta, row["delta_" + key]):
                raise ValueError(f"Incorrect paired difference: {frame} {key}")
            wins += delta < 0
        if wins != expected:
            raise ValueError(f"Unexpected KITTI48 win count: {key} {wins}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", nargs="+", type=Path, default=[], help="Evaluation CSVs")
    args = parser.parse_args()
    check_weights()
    groups = load_archive()
    total = sum(map(len, groups.values()))
    scores = check_scores(aggregate(groups))
    check_timing()
    check_paired(groups)
    print(
        f"Verified 6 checkpoints, 3 controls, 2 ONNX exports, {total:,} frame records, {scores} metric rows"
    )
    print("Checked Table IV latencies, road scene summaries and KITTI48 paired differences")
    for path in args.predictions:
        print(f"Matched {check_predictions(path, groups)} frame records in {path}")


if __name__ == "__main__":
    main()
