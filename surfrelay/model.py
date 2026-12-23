"""Load a trained SurfRelay-Stereo model and predict native-resolution disparity."""

from pathlib import Path

import numpy as np

from .checkpoints import MODELS, SEEDS, WEIGHTS, verified_weight

ALIGNED = ("aligned", "aligned-eager")


def add_model_arguments(parser, *, allow_onnx=False, all_seeds=False):
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--las2-source", type=Path, default=Path("LiteAnyStereo"))
    parser.add_argument("--seed", type=int, choices=SEEDS, default=None if all_seeds else SEEDS[0])
    parser.add_argument("--target", choices=("residual", "absolute"), default="residual")
    backends = ("cuda", "graph", *ALIGNED)
    if allow_onnx:
        backends += ("onnx",)
    parser.add_argument("--backend", choices=backends, default="cuda")


def load_predictor(
    las2_source=Path("LiteAnyStereo"),
    seed=SEEDS[0],
    target="residual",
    weights=WEIGHTS,
    *,
    model="surfrelay",
    backend="cuda",
    stage="full",
    use_focus=True,
    no_tail=False,
):
    if model not in MODELS or seed not in SEEDS or target not in ("residual", "absolute"):
        raise ValueError("Unknown model, seed or readout target")
    if target == "absolute" and model != "surfrelay":
        raise ValueError("Only SurfRelay has the absolute-target control")
    if backend not in ("cuda", "graph", "onnx", "ablation", *ALIGNED):
        raise ValueError("Unknown backend")
    if stage not in ("base", "local", "propagation", "full"):
        raise ValueError("Unknown refinement stage")
    if (stage != "full" or not use_focus or no_tail or backend == "ablation") and (
        model != "surfrelay-f" or backend == "onnx"
    ):
        raise ValueError("Refinement controls require native SurfRelay-F")
    if backend == "onnx" and (seed != SEEDS[0] or target != "residual"):
        raise ValueError("ONNX exports are for seed 20261027, residual target only")
    suffix = "onnx" if backend == "onnx" else "pth"
    if no_tail:
        path = verified_weight(Path(weights) / "ablations" / f"surfrelay-f-no-tail-{seed}.pth")
    else:
        path = verified_weight(Path(weights) / f"{model}-{seed}.{suffix}")
    if backend == "onnx":
        run = _onnx(path)
    else:
        run = _cuda(path, seed, target, model, backend, las2_source, stage, use_focus)

    def predict(left, right):
        if (
            left.dtype != np.uint8
            or right.dtype != np.uint8
            or left.shape != right.shape
            or left.ndim != 3
            or left.shape[2] != 3
            or left.shape[0] < 1
            or left.shape[1] < 3
        ):
            raise ValueError("Expected equal-size uint8 RGB arrays, at least three pixels wide")
        result = run(left, right)
        if (
            result.shape != left.shape[:2]
            or result.dtype != np.float32
            or (backend not in ALIGNED and not np.isfinite(result).all())
        ):
            raise ValueError("Invalid native-resolution disparity")
        return result

    return predict


def _onnx(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    # ORT 1.23.2 rewrites a shape consumed by the propagation Loop incorrectly.
    if path.name.startswith("surfrelay-f-"):
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def run(left, right):
        if left.shape != (384, 1248, 3):
            raise ValueError("ONNX expects 384 x 1248 RGB views without resizing")
        inputs = {
            key: np.ascontiguousarray(view.transpose(2, 0, 1)[None], dtype=np.float32)
            for key, view in (("left", left), ("right", right))
        }
        return session.run(["disparity"], inputs)[0][0, 0]

    return run


def _cuda(path, seed, target, model, backend, las2_source, stage, use_focus):
    import torch

    from .backbone import StereoBackbone, prepare_backbone
    from .kernels import match_lookup
    from .readout import Readout, predict_disparity

    with path.open("rb") as stream:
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
    if model == "surfrelay":
        backbone.load_state_dict(state["backbone"], strict=True)
    network = prepare_backbone(backbone.eval().requires_grad_(False).cuda())
    head = (
        Readout()
        .eval()
        .requires_grad_(False)
        .cuda()
        .to(dtype=torch.float16, memory_format=torch.channels_last)
    )
    lookup = state["lookup"].cuda()
    if model == "surfrelay-f":
        # F adaptation was trained against the already fused Conv/BatchNorm topology.
        network.load_state_dict(state["backbone"], strict=True)
        head.load_state_dict(state["readout"], strict=True)
    else:
        head.load_state_dict(state["readout"][target], strict=True)
    if model == "surfrelay-f" or backend in ALIGNED:
        from .focal.predict import build_forward

        forward = build_forward(
            network,
            head,
            lookup,
            state.get("refinement"),
            stage=stage,
            use_focus=use_focus,
            fused=backend != "ablation",
        )
        if backend in ALIGNED:
            from .aligned import AlignedPredictor

            return AlignedPredictor(forward, graph=backend == "aligned")
    else:
        positions = torch.arange(48, device="cuda")[None, :, None, None]

        def forward(pixels):
            disparity = predict_disparity(network, head, positions, pixels)
            return match_lookup(pixels, disparity, "stereo", lookup, 1.0)

    cached = None

    @torch.inference_mode()
    def run(left, right):
        nonlocal cached
        pair = torch.from_numpy(np.stack((left, right)))
        with torch.autocast("cuda", cache_enabled=False):
            if backend in ("cuda", "ablation"):
                return forward(pair.cuda()).cpu().numpy()
            # Retain just the current resolution. Every replay returns its own CPU array.
            if cached is None or cached[0].shape != pair.shape:
                cached = None
                pixels = pair.cuda()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        forward(pixels)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = forward(pixels)
                cached = pixels, graph, output
            pixels, graph, output = cached
            pixels.copy_(pair)
            graph.replay()
            return output.cpu().numpy()

    return run
