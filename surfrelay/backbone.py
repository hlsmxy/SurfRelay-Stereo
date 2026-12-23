"""LAS2-M feature extraction and the compact stereo backbone."""

import copy
import importlib
import subprocess
import sys
import types

import torch
from torch import nn

LAS2_COMMIT = "8c97bd4c4da3712c2ac60003a23201dfdb5935f4"


def load_las2(source):
    source = source.resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if commit != LAS2_COMMIT or dirty:
        raise RuntimeError("LAS2 author source must match the pinned clean commit")
    name = "surfrelay_las2"
    path = source / "core"
    if name in sys.modules:
        if list(sys.modules[name].__path__) != [str(path)]:
            raise RuntimeError("another LAS2 source is already imported")
    else:
        namespace = types.ModuleType(name)
        namespace.__path__ = [str(path)]
        namespace.__package__ = name
        sys.modules[name] = namespace
    return importlib.import_module(f"{name}.models")


class RightDescriptor(nn.Module):
    """Stride-4/8 right branch, with no execution of the /16 and /32 pyramid."""

    def __init__(self, features):
        super().__init__()
        self.patch = copy.deepcopy(features.backbone.patch_embed)
        self.stage0 = copy.deepcopy(features.backbone.stages_0)
        self.stage1 = copy.deepcopy(features.backbone.stages_1)
        self.fusion = copy.deepcopy(features.fpn_layer2)
        self.output = copy.deepcopy(features.out_conv)

    def forward(self, image):
        early = self.stage0(self.patch(image))
        context = self.stage1(early)
        return self.output(self.fusion(context, early))


class StereoBackbone(nn.Module):
    """Left feature pyramid, shallow right branch and half-width aggregation MLPs."""

    def __init__(self, las2):
        super().__init__()
        self.base = load_las2(las2).build_model("las2", fnet_pretrained=False, model_size="m")
        for block in self.base.cost_agg.modules():
            if type(block).__name__ == "FasterNetBlock":
                first, norm, activation, last = block.mlp
                hidden = max(8, (first.out_channels // 2) // 8 * 8)
                block.mlp = nn.Sequential(
                    nn.Conv2d(first.in_channels, hidden, 1, bias=False),
                    nn.BatchNorm2d(hidden, eps=norm.eps, momentum=norm.momentum),
                    activation,
                    nn.Conv2d(hidden, last.out_channels, 1, bias=False),
                )
        self.right = RightDescriptor(self.base.fnet)


def prepare_backbone(network):
    """Fuse adjacent convolution and batch normalization layers for FP16 inference."""
    for module in list(network.modules()):
        if isinstance(module, nn.Sequential):
            children = list(module._modules.items())
            for (name, conv), (bn_name, norm) in zip(children, children[1:], strict=False):
                if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                    module._modules[name] = torch.nn.utils.fusion.fuse_conv_bn_eval(conv, norm)
                    module._modules[bn_name] = nn.Identity()
    for module in network.modules():
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            module.to(dtype=torch.float16, memory_format=torch.channels_last)
    return network
