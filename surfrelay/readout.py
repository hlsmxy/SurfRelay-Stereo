"""Competition-aware disparity readout and native-resolution reconstruction."""

import torch
from torch import nn
from torch.nn import functional

from .kernels import (
    correlation,
    local_band,
    native_input,
    other_claims,
    plane_decode,
    rgb_phases,
    tile_photo,
)

PARAMETERS = 3 + 16 + 9 * 16


class Readout(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        # Left descriptor, posterior, photometry, coarse disparity, RGB phases,
        # local correlations and competing posterior mass, in concatenation order.
        self.input = nn.Conv2d(40 + 48 + 10 + 1 + 48 + 28 + 48, width, 1)
        self.local = nn.Conv2d(width, width, 3, padding=1)
        self.surround = nn.Conv2d(width, width, 3, padding=2, dilation=2)
        self.output = nn.Conv2d(width, PARAMETERS + 48, 1)

    def forward(self, features):
        hidden = functional.silu(self.input(features))
        hidden = hidden + functional.silu(self.local(hidden))
        hidden = hidden + functional.silu(self.surround(hidden))
        return self.output(hidden)


def assemble(left, probability, coarse, photo):
    return torch.cat(
        (left, probability.to(left.dtype) * 4, photo.to(left.dtype), (coarse / 48).to(left.dtype)),
        dim=1,
    )


def posterior_logits(logits, outputs):
    residual = 5 * (outputs[:, PARAMETERS:].float() * 0.2).tanh()
    return logits.float() + residual, outputs[:, :PARAMETERS]


def posterior_disparity(logits, bins):
    return (logits.softmax(1) * bins).sum(1, keepdim=True) * 4


def predict_disparity(network, head, positions, pixels):
    height, width = pixels.shape[1:3]
    images = native_input(network, pixels)
    features = network.base.fnet(images[:1])
    right = network.right(images[1:])
    logits = network.base.cost_agg(correlation(features[0], right), features)
    probability = logits.float().softmax(1)
    coarse = (probability * positions).sum(1, keepdim=True) * 4
    encoded = assemble(features[0], probability, coarse, tile_photo(pixels, coarse))
    joined = torch.cat(
        (encoded, rgb_phases(pixels, coarse), local_band(features[0], right, coarse)), dim=1
    )
    joined = joined.to(memory_format=torch.channels_last)
    joined = torch.cat((joined, other_claims(probability.contiguous())), dim=1)
    adjusted, values = posterior_logits(logits, head(joined.to(memory_format=torch.channels_last)))
    return plane_decode(posterior_disparity(adjusted, positions), None, values, height, width, 1.0)
