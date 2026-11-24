"""Load a trained SurfRelay-Stereo model and predict native-resolution disparity."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from .backbone import StereoBackbone, prepare_backbone
from .kernels import match_lookup
from .readout import Readout, predict_disparity


SEEDS = (20261027, 20261028, 20261029)
WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


def load_predictor(las2_source, seed=SEEDS[0], target="residual", weights=WEIGHTS):
    if seed not in SEEDS or target not in ("residual", "absolute"):
        raise ValueError("Unknown seed or readout target")
    weights = Path(weights)
    filename = f"surfrelay-{seed}.pth"
    checksums = {}
    for line in (weights / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        checksums[name] = digest
    with (weights / filename).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksums[filename]:
            raise ValueError(f"Checkpoint checksum differs for {filename}")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if state["seed"] != seed:
        raise ValueError("Checkpoint seed differs from its filename")

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    backbone = StereoBackbone(Path(las2_source))
    backbone.load_state_dict(state["backbone"], strict=True)
    network = prepare_backbone(backbone.eval().requires_grad_(False).cuda())
    head = Readout()
    head.load_state_dict(state["readout"][target], strict=True)
    head.eval().requires_grad_(False).cuda().to(
        dtype=torch.float16, memory_format=torch.channels_last
    )
    lookup = state["lookup"].cuda()
    positions = torch.arange(48, device="cuda")[None, :, None, None]

    def predict(left, right):
        if (
            left.dtype != np.uint8 or right.dtype != np.uint8
            or left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3
        ):
            raise ValueError("Expected a rectified pair of equally sized uint8 RGB arrays")
        pixels = torch.as_tensor(np.stack((left, right)), device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", cache_enabled=False):
            disparity = predict_disparity(network, head, positions, pixels)
            result = match_lookup(pixels, disparity, "stereo", lookup, 1.0).cpu().numpy()
        if result.shape != left.shape[:2] or result.dtype != np.float32 or not np.isfinite(result).all():
            raise ValueError("Invalid native-resolution disparity")
        return result

    return predict
