# Benchmark data

The tables describe fixed checkpoints and measured systems. See [model-map.csv](model-map.csv) for earlier experiment names and [protocol.csv](protocol.csv) for settings and limitations. The values are local labeled-data results; they are not public leaderboard entries.

## Accuracy and controls

| Files | Contents |
| --- | --- |
| [versions](versions.csv), [per-seed](per-seed.csv) | Two-version comparison; per-seed metrics for models, controls, drives and weather groups |
| [dev24](dev24.csv), [transfer](transfer.csv), [subsets](subsets.csv) | KITTI comparisons, including foreground, occluded and small-disparity subsets |
| [drivingstereo](drivingstereo.csv), [drives](drives.csv), [weather](weather.csv) | DrivingStereo pooled and per-sequence measurements |
| [controls](controls.csv), [paired](paired.csv) | Supervision controls and paired differences with image-bootstrap intervals |
| [identities](identities.csv) | Source model identities and pre-packaging F adaptation/refinement digests. For downloaded files use [SHA256SUMS](../weights/SHA256SUMS). |

Baselines include Fast-ACVNet, IGEV-RT, LightStereo-M, LAS2-S, LAS2-M, Tail6, IGEV++ and DiffuVolume. GT denotes labeled adaptation and LRC adds consistency-filtered pseudo-labels. Pretraining, additional supervision and implementation effort vary. Missing measurements should not be interpreted as zero. Dev24 was used repeatedly for model selection. DrivingStereo was used during LAS2 pretraining and the exact pretraining frame overlap is unknown.

## Metrics

- D1 is the percentage of positive disparity labels with absolute error strictly greater than both 3 px and 5% of the label. EPE is mean absolute disparity error in pixels. Foreground uses positive object labels, occlusion uses the all-label pixels missing from the non-occluded map, and small disparity is below 10 px.
- KITTI 2012 Out-3 averages the percentage with error above 3 px **over images**. Other error rates pool labeled pixels within a seed, then report the mean and sample standard deviation over three seeds. FullVal72 pools the underlying Dev24 and KITTI48 counts. Paired 95% intervals use 20,000 shared image-bootstrap draws, conditional on the trained seeds.
- KITTI 2015 depth uses the rectified projection matrices. Invalid predicted depth is replaced by 1,000 m and larger predictions are clipped. Ground-truth depth defines the inclusive 2-80 m and 40-80 m bands.
- DrivingStereo uses the rectified focal length times the physical baseline, without a depth cap. A nonpositive prediction at any far label makes full-support far MAE undefined for that seed and the three-seed mean. SurfRelay seed 20261029 has one such pixel in rain. The [common mask](../data/README.md#drivingstereo) retains 20,334,513 of 20,334,514 far pixels; [weather-exclusion.csv](weather-exclusion.csv) records the removed invalid count and finite error contribution for each seed.

## Frame archive

[per-frame.csv.gz](per-frame.csv.gz) is a gzipped CSV with **60,102 rows**: 2 models x 3 seeds x (24 + 48 + 194 + 7,751 + 2,000) labeled pairs. The key is `model,seed,split,frame`. Keep frame IDs as strings to preserve leading zeros. Empty fields are unavailable, not zeros.

- `pixels`, `d1_bad`, `abs_error_px` and `out3_bad` store counts and summed errors, not averages. Prefixes `fg_`, `occ_` and `small_` denote the corresponding KITTI subsets.
- `depth_` and `far_` fields give label counts and absolute depth error sums in meters. `far_invalid` counts invalid predictions. DrivingStereo error sums include only finite supported errors; always check the invalid count before division.
- `prediction_sha256` covers the contiguous FP32 disparity bytes, without a NumPy file header. Dev24 originally recorded counts only. The archive uses the full weather mask.

Run `python verify.py` from the repository root to reconstruct the two models' 132 metric rows from these records and the exclusion table, without downloading any images. [Evaluation commands](../data/README.md) can also export new per-frame CSVs for strict comparison.

## Timing and memory

| Platform | Measurements |
| --- | --- |
| RTX 4090 | [Independent](rtx4090.csv), [interleaved](rtx4090-interleaved.csv), [request samples](rtx4090-requests.csv) |
| Jetson Orin Nano | [Comparison](jetson.csv), [memory status](jetson-memory.csv), [request samples](jetson-requests.csv) |
| Hi3403 | [Historical OM experiment](hi3403.csv) on 24 pairs, 18 of which overlap Train128 |

Timing runs start with CPU RGB8 and end with CPU FP32 disparity. They exclude disk I/O, setup, compilation and graph capture. RTX 4090 independent sessions have 120 requests per model and backend. The interleaved session uses 432 requests per arm; F uses more extensive fusion. These are implementation-level measurements, not a controlled estimate of the cost of adding refinement.

Jetson used 10 W, 3,310 MiB shared RAM, no swap, one 384 x 1248 pair, batch one, FP16 autocast, five warmups and twenty timed requests per backend. FPS uses mean latency, not median latency. Jetson D1/EPE are single-pair functional checks. **OOM** for IGEV++ and DiffuVolume means the run crossed the 256 MiB free-memory guard; no driver allocation failure, OS kill or CPU fallback was recorded.
