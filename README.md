# SurfRelay-Stereo

**SurfRelay for Efficient Road Stereo Matching with Competition-Aware Readout**

SurfRelay estimates a dense, left-view disparity map from a rectified stereo pair. The main model uses one compact stereo backbone, a competition-aware readout, a plane decoder and a fixed lookup table. **SurfRelay-F** (formerly **FocalTail**) adds scale-aware adaptation, shared focus filtering, local correction and selective neighbor propagation.

[Weights](#weights) | [Dataset preparation](data/README.md) | [Results and protocols](results/README.md) | [Offline verification](#verification)

## Quick start: CPU

Git includes all checkpoints and both ONNX models. Use Python 3.11 and run commands from the repository root. The two synthetic example views need no dataset download.

```bash
git clone https://github.com/hlsmxy/SurfRelay-Stereo.git
cd SurfRelay-Stereo
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-onnx.txt
python infer.py --backend onnx --left examples/left.png --right examples/right.png --output outputs/main.npy
python infer.py --backend onnx --model surfrelay-f --left examples/left.png --right examples/right.png --output outputs/f.npy
```

The output is an H x W float32 NumPy array in **input-image pixels**, not metric depth. On the example pair, the mean disparities are approximately 12.3345 px and 12.3802 px. The ONNX exports use fixed 384 x 1248 views, seed `20261027` and residual targets. No automatic resizing is applied. For direct ONNX Runtime integration, pass `left` and `right` as RGB float32 arrays of shape `[1,3,384,1248]` in the 0-255 range. Output `disparity` is `[1,1,384,1248]`. For SurfRelay-F, disable ORT graph optimization as in [model.py](surfrelay/model.py) to avoid an incorrect Loop shape rewrite in ORT 1.23.2.

## Weights

| Model | PyTorch checkpoints by seed | ONNX (20261027) |
| --- | --- | --- |
| SurfRelay | [20261027](weights/surfrelay-20261027.pth), [20261028](weights/surfrelay-20261028.pth), [20261029](weights/surfrelay-20261029.pth) | [opset 11](weights/surfrelay-20261027.onnx) |
| SurfRelay-F | [20261027](weights/surfrelay-f-20261027.pth), [20261028](weights/surfrelay-f-20261028.pth), [20261029](weights/surfrelay-f-20261029.pth) | [opset 17](weights/surfrelay-f-20261027.onnx) |

Each PTH is self-contained for its model and seed; F does not need a separate main checkpoint. SurfRelay includes the residual head and the matched absolute-target control. F includes the adapted backbone and readout, lookup table and refinement weights. The loader checks [SHA-256 digests](weights/SHA256SUMS) before loading. These are inference checkpoints without optimizer state.

## Native CUDA inference

The reference environment is Linux, Python 3.11, PyTorch 2.9.1, Triton 3.5.1 and an RTX 4090 with a CUDA 13 compatible driver. Use a clean checkout of the pinned [LiteAnyStereo](https://github.com/TomTomTommi/LiteAnyStereo) source. No additional pretrained backbone download is required.

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-cuda.txt
git clone https://github.com/TomTomTommi/LiteAnyStereo.git
git -C LiteAnyStereo checkout 8c97bd4c4da3712c2ac60003a23201dfdb5935f4
python infer.py --left examples/left.png --right examples/right.png --output outputs/main-cuda.npy
python infer.py --model surfrelay-f --backend graph --left examples/left.png --right examples/right.png --output outputs/f-graph.npy
```

The default is `--model surfrelay --seed 20261027 --target residual --backend cuda`. Choose `--backend graph` to cache a CUDA Graph for repeated inputs of one shape, or `--target absolute` for the main-model supervision control. Use `--las2-source PATH` for a different LiteAnyStereo checkout. Native CUDA runs on the original grid, with internal padding and cropping. Its FP16 computation need not agree bitwise with FP32 ONNX.

### Python API

```python
import numpy as np
from PIL import Image
from surfrelay.model import load_predictor

predict = load_predictor(model="surfrelay-f", backend="graph", seed=20261027)
with Image.open("examples/left.png") as a, Image.open("examples/right.png") as b:
    disparity = predict(np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB")))
```

Reuse the predictor for subsequent equal-size uint8 RGB pairs. Use `backend="onnx"` for the CPU example.

## Evaluation

Use the [dataset guide](data/README.md) to prepare labeled KITTI and DrivingStereo pairs. Both evaluators use CUDA, run all three seeds by default and accept `--seed` for a single checkpoint. The commands below evaluate the main model on KITTI48 and F on Test7751.

```bash
python evaluate_kitti.py --root datasets/kitti2015 --split KITTI48 --backend graph --output outputs/kitti48.csv
python evaluate.py --model surfrelay-f --backend graph --split Test7751 \
  --left datasets/test/left --right datasets/test/right \
  --disparity datasets/test/disparity --calibration datasets/test/calibration \
  --output outputs/test-f.csv
```

### Selected results

Accuracy entries are three-seed means on labeled data. Lower is better. These are local evaluations, not hidden test leaderboard scores.

| Dataset or hardware | Metric | SurfRelay | SurfRelay-F |
| --- | --- | ---: | ---: |
| KITTI 2015 Dev24 | D1 (%) | 1.502 | 1.400 |
| KITTI 2015 KITTI48 | D1 / foreground D1 (%) | 2.297 / 7.856 | 2.215 / 7.762 |
| KITTI 2015 KITTI48 | 40-80 m MAE (m) | 3.036 | 2.563 |
| KITTI 2012 training | Out-3 (%) | 3.353 | 3.076 |
| DrivingStereo Test7751 | D1 (%) | 1.464 | 1.265 |
| DrivingStereo Test7751 | 40-80 m MAE (m) | 4.023 | 4.307 |
| DrivingStereo Weather2000 | D1 (%) | 1.949 | 1.703 |
| DrivingStereo Weather2000 | Common-mask 40-80 m MAE (m) | 3.977 | 3.850 |
| RTX 4090, interleaved | CUDA Graph p50 (ms) | 5.455 | 3.052 |
| Jetson Orin Nano, 10 W | CUDA Graph p50 (ms) | 108.23 | 151.71 |

F reduces D1 on these splits but increases far-depth MAE on Test7751. The RTX and Jetson timing rows come from separate benchmark sessions with different optimizations. The reference CLI is not the timing harness. Dev24 informed model selection. LAS2 pretraining used DrivingStereo; frame overlap is unresolved. See [protocols and baselines](results/README.md) for the complete comparisons and mask definitions.

## Verification

```bash
python verify.py
python -m unittest discover -s tests -v
```

The first command uses only the standard library. It checks all eight model files, split coverage, 60,102 frame records and 132 rows of seed values, means and sample standard deviations for the two models. Tests use NumPy and Pillow; ONNX and supervision tests run when their dependencies are installed. To compare fresh CUDA output against the archive:

```bash
python verify.py --predictions outputs/kitti48.csv outputs/test-f.csv
```

The optional comparison requires complete splits for the selected seeds and residual target. It checks per-frame counts and prediction digests where archived. This strict replay targets the reference GPU stack. Different numerical implementations may change hashes even when aggregate metrics are close.

## Training components and credits

[supervision.py](surfrelay/supervision.py) provides teacher blending, residual transfer, the readout student loss and the focal tail loss. `make_targets(truth, lrc, gt_teacher)` takes native H x W disparity arrays. Use the resulting `surface` map for the main model or `absolute` for the control. The F objective adds twice `focal_tail_loss` on magnified crops with measured 40-80 m labels. These components are not an end-to-end training pipeline. Teacher maps, raw datasets and third-party baseline weights are not bundled.

Third-party notices: [LiteAnyStereo](licenses/lite-any-stereo-mit.txt) and [RAFT-Stereo](licenses/raft-stereo-mit.txt). Dataset access and use are subject to the original providers' terms.
