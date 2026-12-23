# Benchmark data

The numbered CSVs follow *SurfRelay for Efficient Road Stereo Matching with Competition-Aware Readout and Selective Local Refinement*. They preserve the printed precision of the manuscript. Files without table numbers contain the underlying measurements, replays or historical controls. See [model-map.csv](model-map.csv) and [protocol.csv](protocol.csv) for settings and limitations.

| Manuscript | CSV | Scope |
| --- | --- | --- |
| I | [Controlled KITTI](table-1-kitti.csv) | Dev24, KITTI48 and labeled KITTI 2012, three seeds |
| II | [Published comparison methods](table-2-references.csv) | 17 reference methods and their reported latencies, not re-timed here. Private SurfRelay test submissions are not public leaderboard entries and are omitted. |
| III | [DrivingStereo](table-3-drivingstereo.csv) | Printed D1 and far MAE. Read the [support note](#depth-support) before comparing against the archive. |
| IV | [Aligned runtime](table-4-runtime.csv) | Parameters, FLOPs, RTX 4090 and Jetson Orin Nano 4G, including memory-guard outcomes |
| V | [Refinement](table-5-refinement.csv) | Stepwise additions, leave-one-out and optical defocus. [Separate replay](ablation-replay.csv) |
| VI | [Base model](table-6-base.csv) | Backbone, metric-depth loss, calibration, withheld targets and readout training. [Competition control](competition.csv) |

Figure 4: [three-seed per-frame differences](kitti48-by-frame.csv) are F minus main. All 48 far MAE differences are negative (range -1.112 to -0.051 m); 43 D1 differences are negative. For overall estimates use [pixel-pooled paired results](paired.csv), not the average of the 48 differences.

## Accuracy and controls

| Files | Contents |
| --- | --- |
| [versions](versions.csv), [per-seed](per-seed.csv) | Two-version comparison; per-seed metrics for models, controls, drives and weather groups |
| [dev24](dev24.csv), [transfer](transfer.csv), [subsets](subsets.csv) | KITTI comparisons, including foreground, occluded and small-disparity subsets |
| [drivingstereo](drivingstereo.csv), [drives](drives.csv), [weather](weather.csv) | Full-support DrivingStereo pooled and per-sequence measurements, distinct from Table III |
| [controls](controls.csv), [paired](paired.csv) | Supervision controls and paired differences with image-bootstrap intervals |
| [identities](identities.csv) | Source model identities and pre-packaging F adaptation/refinement digests. For downloaded files use [SHA256SUMS](../weights/SHA256SUMS). |

Baselines include Fast-ACVNet, IGEV-RT, LightStereo-M, LAS2-S, LAS2-M, Tail6, IGEV++ and DiffuVolume. GT denotes labeled adaptation and LRC adds consistency-filtered pseudo-labels. Pretraining, additional supervision and implementation effort vary. Missing measurements should not be interpreted as zero. Dev24 was used repeatedly for model selection. DrivingStereo was used during LAS2 pretraining and the exact pretraining frame overlap is unknown.

## Metrics

- D1 is the percentage of positive disparity labels with absolute error strictly greater than both 3 px and 5% of the label. EPE is mean absolute disparity error in pixels. Foreground uses positive object labels, occlusion uses the all-label pixels missing from the non-occluded map, and small disparity is below 10 px.
- KITTI 2012 Out-3 averages the percentage with error above 3 px **over images**. Other error rates pool labeled pixels within a seed, then report the mean and sample standard deviation over three seeds. FullVal72 pools the underlying Dev24 and KITTI48 counts. Paired 95% intervals use 20,000 shared image-bootstrap draws, conditional on the trained seeds.
- KITTI 2015 depth uses the rectified projection matrices. Invalid predicted depth is replaced by 1,000 m and larger predictions are clipped. Ground-truth depth defines the inclusive 2-80 m and 40-80 m bands.
- DrivingStereo uses the rectified focal length times the physical baseline, without a depth cap. A nonpositive prediction at any far label makes full-support far MAE undefined for that seed and the three-seed mean. SurfRelay seed 20261029 has one such pixel in rain. The [common mask](../data/README.md#drivingstereo) retains 20,334,513 of 20,334,514 far pixels; [weather-exclusion.csv](weather-exclusion.csv) records the removed invalid count and finite error contribution for each seed.

## Depth support

The manuscript describes a common far-depth mask across models. The archived files available here establish two specific comparisons, not a single joint mask across every baseline. The full-support and common-mask diagnostics below are both reproducible. The masks never alter D1, EPE or the actual predictions.

| Split and support | Far pixels | SurfRelay (m) | SurfRelay-F (m) |
| --- | ---: | ---: | ---: |
| Weather2000 full | 20,334,514 | Undefined | 3.849702 |
| Weather2000 common | 20,334,513 | 3.977043 | 3.849689 |
| Test7751 full | 79,801,917 | 4.023268 | 4.306647 |
| Test7751 common | 79,800,485 | 4.023031 | 4.306482 |

Weather2000 excludes one rainy pixel for both models and the absolute control. The Test7751 diagnostic uses the [1,432 archived exclusions](../data/test7751-exclusions.csv) across 217 frames from the IGEV-RT comparison. [Removed finite error sums](test7751-exclusion.csv) are provided by model, seed and frame. The printed F result of 4.307 m on Test7751 matches the full-support result after rounding; using the archived common mask gives 4.306 m. Do not treat the Table III baseline values as recomputed from these two masks.

## Module ablations

[ablate.py](../ablate.py) sweeps three seeds at native resolution. Use `--config` to select one or more entries. Without it, all reported configurations run for the chosen split.

| Config | Computation |
| --- | --- |
| `main` | SurfRelay |
| `joint`, `tail` | Adapted output through the LUT before filtering or refinement, without and with the tail loss |
| `focus` | Adapted network with shared focus filtering, through the LUT |
| `local`, `full` | Add bounded correction, then selective propagation |
| `no-tail`, `no-local` | Full pipeline using the [no-tail checkpoints](../weights/ablations/SHA256SUMS), or propagation without local correction (Dev24 only in the paper) |
| `blur-no-focus`, `blur-focus` | Both images blurred with a 5 x 5 Gaussian, sigma 1.2, then F without or with the shared focus filter |

Table I and Table V are distinct runs. The KITTI48 ablation uses the original aggregation operators with fused F posterior moments. All 108 seed-level values in the replay agree with the archived sweep within numerical precision. The Dev24 replay uses the released fused path and does **not** match every printed Table V value. For example, defocused D1 without/with filtering is 1.577/1.468% in the replay and 1.582/1.472% in the table. The original Dev24 ablation environment has not been independently established. Keep these data separate.

## Frame archive

[per-frame.csv.gz](per-frame.csv.gz) is a gzipped CSV with **60,102 rows**: 2 models x 3 seeds x (24 + 48 + 194 + 7,751 + 2,000) labeled pairs. The key is `model,seed,split,frame`. Keep frame IDs as strings to preserve leading zeros. Empty fields are unavailable, not zeros.

- `pixels`, `d1_bad`, `abs_error_px` and `out3_bad` store counts and summed errors, not averages. Prefixes `fg_`, `occ_` and `small_` denote the corresponding KITTI subsets.
- `depth_` and `far_` fields give label counts and absolute depth error sums in meters. `far_invalid` counts invalid predictions. DrivingStereo error sums include only finite supported errors; always check the invalid count before division.
- `prediction_sha256` covers the contiguous FP32 disparity bytes, without a NumPy file header. Dev24 originally recorded counts only. The archive uses the full weather mask.

Run `python verify.py` from the repository root to reconstruct the two models' 134 metric rows from these records and the exclusion tables, without downloading any images. [Evaluation commands](../data/README.md) can also export new per-frame CSVs for strict comparison.

## Timing and memory

| Platform | Measurements |
| --- | --- |
| RTX 4090 (Table IV) | [Aligned requests](rtx4090-aligned-requests.csv) for six 2D systems and two F stage diagnostics, 1,680 requests total |
| RTX 4090 (historical) | [Independent](rtx4090.csv), [interleaved](rtx4090-interleaved.csv), [available samples](rtx4090-requests.csv) |
| Jetson Orin Nano 4G | [Comparison](jetson.csv), [memory status](jetson-memory.csv), [requests](jetson-requests.csv), [stage diagnostics](jetson-stage-requests.csv) |
| Hi3403 | [Historical OM experiment](hi3403.csv) on 24 pairs, 18 of which overlap Train128 |

Timing runs start with CPU RGB8 and end with owned CPU FP32 disparity. They exclude disk I/O, setup, compilation and graph capture. RTX 4090 uses seed 20261027, five timed requests on each of 24 Dev24 pairs and FPS = 1000 / Graph p50 ms. The six 2D systems (SurfRelay, SurfRelay-F, LAS2-S, LAS2-M, Tail6 and LightStereo-M) use the aligned pipeline. Fast-ACVNet, IGEV-RT, IGEV++ and DiffuVolume use their independent sessions. The older 432-request interleaved run is not the source of Table IV.

Figure 6 profiles cumulative SurfRelay-F Graph p50 at three stages. On RTX 4090, base + LUT, local and full take 2.680, 2.992 and 3.124 ms. On Jetson the diagnostic run gives 107.88, 133.72 and 151.75 ms. Its full p50 differs from the 151.71 ms in the ten-system Jetson run. FLOPs are manuscript estimates, not measured GPU counters.

Jetson used 10 W, 3,310 MiB shared RAM, no swap, one 384 x 1248 pair, batch one, FP16 autocast, five warmups and twenty timed requests per backend. FPS uses mean latency, not median latency. Jetson D1/EPE are single-pair functional checks. **OOM** for IGEV++ and DiffuVolume means the run crossed the 256 MiB free-memory guard; no driver allocation failure, OS kill or CPU fallback was recorded.

## Real-road evaluation

The paper reports 377 eligible frames out of 650 with 59,517 deduplicated sparse SIFT matches. F lowered median error on 228/377 frames. These are sparse consistency measurements, not dense ground truth. The [three selected scenes](road-scenes.csv) contain the Fig. 7 statistics recomputed by bilinear sampling of the Jetson FP32 output at the original SIFT locations. [Timing samples](road-requests.csv) contain five requests per scene and model. Raw camera images, correspondences and disparity maps are not distributed.
