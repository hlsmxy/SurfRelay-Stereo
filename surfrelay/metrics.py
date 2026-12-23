"""Aggregate native-grid per-frame measurements from the evaluation or the CSV archive."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

SIZES = {"Dev24": 24, "KITTI48": 48, "KITTI2012": 194, "Test7751": 7751, "Weather2000": 2000}
RAIN_FRAME = "2018-08-17-09-45-58_2018-08-17-10-29-40-145"
RAIN_YX = (123, 873)
WEATHER = {
    "2018-10-19-09-30-39": "sunny",
    "2018-10-31-06-55-01": "cloudy",
    "2018-10-25-07-37-26": "foggy",
    "2018-08-17-09-45-58": "rainy",
}


def exclusions(split):
    """Fixed far-depth exclusions, not masks inferred from a requested model's output."""
    if split == "Weather2000":
        return {RAIN_FRAME: [RAIN_YX]}
    if split != "Test7751":
        raise ValueError(f"No common-depth mask for {split}")
    path = Path(__file__).resolve().parents[1] / "data/test7751-exclusions.csv"
    points = defaultdict(list)
    with path.open(encoding="ascii", newline="") as f:
        for row in csv.DictReader(f):
            points[row["frame"]].append((int(row["y"]), int(row["x"])))
    if (
        len(points) != 217
        or sum(map(len, points.values())) != 1432
        or any(len(set(x)) != len(x) for x in points.values())
        or not points.keys() <= set(frame_ids(split))
    ):
        raise ValueError("Invalid Test7751 common-depth mask")
    return dict(points)


def frame_ids(split):
    if split == "KITTI2012":
        return [f"{i:06d}" for i in range(SIZES[split])]
    size = 128 if split == "Train128" else SIZES[split]
    path = Path(__file__).resolve().parents[1] / "data" / (split.lower() + ".txt")
    frames = path.read_text(encoding="ascii").splitlines()
    if len(set(frames)) != size or len(frames) != size or "" in frames:
        raise ValueError(f"Invalid frame IDs in {path}")
    return frames


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, split):
    def total(key):
        return sum(float(row[key]) for row in rows)

    def ratio(numerator, denominator, scale=1.0):
        count = total(denominator)
        return scale * total(numerator) / count if count else None

    result = {
        "D1 (%)": ratio("d1_bad", "pixels", 100),
        "EPE (px)": ratio("abs_error_px", "pixels"),
    }
    if split == "KITTI2012":
        # KITTI 2012 averages image rates; pooling the denominators changes the estimate.
        result["Out-3 (%)"] = mean(100 * int(r["out3_bad"]) / int(r["pixels"]) for r in rows)
        return result
    if split in ("Dev24", "KITTI48", "FullVal72"):
        result["FG D1 (%)"] = ratio("fg_bad", "fg_pixels", 100)
        result["Occ D1 (%)"] = ratio("occ_bad", "occ_pixels", 100)
        result["<10 px D1 (%)"] = ratio("small_bad", "small_pixels", 100)
        result["2-80 m MAE (m)"] = ratio("depth_error_m", "depth_pixels")
    elif split in ("Test7751", "Weather2000"):
        result["Invalid far (pixels)"] = total("far_invalid")
        if result["Invalid far (pixels)"]:
            result["40-80 m MAE (m)"] = None
            return result
    else:
        raise ValueError(f"Unknown split: {split}")
    result["40-80 m MAE (m)"] = ratio("far_error_m", "far_pixels")
    return result
