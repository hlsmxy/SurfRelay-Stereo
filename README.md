# SurfRelay-Stereo

Inference and pretrained weights for *SurfRelay-Stereo for Low-Latency Road Stereo Matching with a Single Backbone*. Each checkpoint contains the deployed backbone, both readout heads and the disparity lookup table for one seed.

## Setup

The reference environment uses Linux, Python 3.11, PyTorch 2.9.1, Triton 3.5.1 and an RTX 4090 with a CUDA 13 compatible driver. Cloning this repository downloads all three checkpoints. Run the following from a shell with Git and Python 3.11.

```bash
git clone https://github.com/hlsmxy/SurfRelay-Stereo.git
cd SurfRelay-Stereo
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install timm==1.0.28 numpy==2.2.6 Pillow==12.3.0 scipy==1.17.1 opencv-python==4.14.0.94 PyYAML==6.0.3 requests==2.34.2
git clone https://github.com/TomTomTommi/LiteAnyStereo.git
git -C LiteAnyStereo checkout 8c97bd4c4da3712c2ac60003a23201dfdb5935f4
(cd weights && sha256sum -c SHA256SUMS)
```

## Predict one stereo pair

Supply two rectified images of equal size. The output is a native-resolution FP32 NumPy array of horizontal disparities in input-image pixels. The default selects SurfRelay’s residual head and seed 20261027. Use `--target absolute` for the equal-budget teacher-disparity student and `--seed` to select 20261027, 20261028 or 20261029.

```bash
python infer.py --left left.png --right right.png --output disparity.npy
```

To check the reference prediction, use KITTI 2015 training frame `000005_10.png` from `image_2` and `image_3`. On the reference environment the SHA-256 of the default output’s FP32 pixel bytes is `e90b12e2e0f442499bf7610a37fdfa16bb00a6312d24d49adf2c0bc2617c8a84`. [KITTI 2015](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php)

```bash
python -c "import hashlib, numpy as np; print(hashlib.sha256(np.load('disparity.npy').tobytes()).hexdigest())"
```

## Reproduce the DrivingStereo result

Extract the left images, right images and 16-bit disparity labels for all 7,751 half-resolution test pairs into separate directories. Point `--calibration` at the directory containing the per-sequence rectified calibration files named `<sequence>.txt`. Use the original image grid. The evaluator matches files by frame ID, pools pixel counts within each seed, then averages the three seed results. [DrivingStereo downloads](https://drivingstereo-dataset.github.io/)

```bash
python evaluate.py --left /path/to/left --right /path/to/right \
  --disparity /path/to/disparity --calibration /path/to/calibration
```

For the default residual head, the paper reports **1.464% D1** and **4.023 m depth MAE at 40–80 m**. With `--target absolute`, the corresponding values are **1.444%** and **3.974 m**. Use `--seed 20261027` to evaluate a single checkpoint.
