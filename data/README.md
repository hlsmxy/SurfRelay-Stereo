# Evaluation data

The text files contain frame IDs, one per line, not images or labels. Obtain the datasets from their providers and keep them outside this directory. Commands assume the [CUDA setup](../README.md#native-cuda-inference) and run from the repository root. No command submits predictions to a benchmark server.

## KITTI

Download the labeled [KITTI 2015 scene flow](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php) stereo data, object maps and camera calibration, and [KITTI 2012 stereo](https://www.cvlibs.net/datasets/kitti/eval_stereo_flow.php?benchmark=stereo) training data. The root argument points to the parent of `training/`.

```text
datasets/kitti2015/training/
    image_2/             <id>_10.png
    image_3/             <id>_10.png
    disp_occ_0/          <id>_10.png
    disp_noc_0/          <id>_10.png
    obj_map/             <id>_10.png
    calib_cam_to_cam/    <id>.txt
datasets/kitti2012/training/
    image_0/             <id>_10.png
    image_1/             <id>_10.png
    disp_occ/            <id>_10.png
```

| Split | Labeled pairs | Role |
| --- | ---: | --- |
| [Train128](train128.txt) | 128 | KITTI 2015 adaptation; not an evaluation set |
| [Dev24](dev24.txt) | 24 | Development and repeated model selection |
| [KITTI48](kitti48.txt) | 48 | Fixed-weight evaluation |
| FullVal72 | 72 | Pooled Dev24 + KITTI48; not independent of Dev24 |
| KITTI2012 | 194 | Every KITTI 2012 training ID, 000000 through 000193 |

The first three ID lists partition all 200 labeled KITTI 2015 frames. Use the first stereo instant (`_10`). Do not replace the all-label map with the non-occluded one.

```bash
python evaluate_kitti.py --backend graph --root datasets/kitti2015 --split Dev24 --output outputs/dev.csv
python evaluate_kitti.py --backend graph --root datasets/kitti2015 --split KITTI48 --output outputs/kitti48.csv
python evaluate_kitti.py --backend graph --root datasets/kitti2012 --split KITTI2012 --model surfrelay-f --output outputs/2012-f.csv
python verify.py --predictions outputs/dev.csv outputs/kitti48.csv outputs/2012-f.csv
```

## DrivingStereo

Download the [DrivingStereo](https://drivingstereo-dataset.github.io/) half-resolution left/right views, disparity maps and matching rectified calibration. Preserve the original image grid. Provide RGB files (JPEG or PNG) with matching stems and 16-bit disparity PNG labels encoded as pixels times 256. Each calibration file is named `<sequence>.txt` where the sequence is the part before the first underscore. Expected fields are `S_rect_101`, `P_rect_101`, `P_rect_103`, `T_101` and `T_103`.

- [Test7751](test7751.txt): 7,751 pairs from four test drives.
- [Weather2000](weather2000.txt): 500 pairs each for sunny, cloudy, foggy and rainy conditions.

The evaluator recursively indexes each input directory. Multiple directories per view are accepted, including shell-expanded globs. Every requested ID must occur exactly once per input type. Without `--split` it scores all matching IDs as a custom set.

```bash
python evaluate.py --split Test7751 --backend graph \
  --left datasets/test/left --right datasets/test/right \
  --disparity datasets/test/disparity --calibration datasets/test/calibration \
  --output outputs/test.csv

python evaluate.py --split Weather2000 --model surfrelay-f --backend graph \
  --left datasets/weather/*/left-image-half-size \
  --right datasets/weather/*/right-image-half-size \
  --disparity datasets/weather/*/disparity-map-half-size \
  --calibration datasets/weather/calibration --output outputs/weather-f.csv
```

Add `--common-mask` for the archived far-depth comparisons. D1 and EPE always use the original labels. Without this flag, far MAE uses full support and is undefined if any far prediction is nonpositive.

- Weather2000 excludes one pixel (zero-based y=123, x=873) on frame `2018-08-17-09-45-58_2018-08-17-10-29-40-145` for every seed and both models.
- Test7751 excludes [1,432 pixels on 217 frames](test7751-exclusions.csv) from the archived IGEV-RT comparison. The file contains only frame IDs and zero-based coordinates. See [depth support](../results/README.md#depth-support) for the difference from the printed Table III.
