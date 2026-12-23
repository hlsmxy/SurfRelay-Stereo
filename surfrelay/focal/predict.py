"""SurfRelay-F inference with parallel encoders and selective refinement."""

import torch

from ..kernels import (
    correlation,
    local_band,
    match_lookup,
    native_input,
    other_claims,
    plane_decode,
    rgb_phases,
    tile_photo,
)
from . import attention, correction, focus, mlp, moments
from .refinement import refinement


def build_forward(network, head, table, state):
    for encoder in (network.base.fnet, network.right):
        encoder.to(memory_format=torch.channels_last)
        mlp.install(encoder, use_spatial=True, encoder=True)
    aggregation = network.base.cost_agg.to(memory_format=torch.channels_last)
    mlp.install(aggregation, use_spatial=True)
    attention.install(aggregation)
    post = refinement()
    post.load_state_dict(state, strict=True)
    post.eval().requires_grad_(False).cuda().half().to(memory_format=torch.channels_last)
    side = torch.cuda.Stream()

    def forward(pair):
        height, width = pair.shape[1:3]
        gain = focus.strength(pair[0])
        pixels = torch.empty_like(pair)
        for i in range(2):
            focus.filter_view(pair[i], gain, pixels[i])
        images = native_input(network, pixels)
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            right = network.right(images[1:])
        features = network.base.fnet(images[:1])
        left = features[0]
        main.wait_stream(side)
        right.record_stream(main)
        logits = aggregation(correlation(left, right), features)
        probability, coarse = moments.moment(logits)
        cues = (
            left,
            probability.to(left.dtype) * 4,
            tile_photo(pixels, coarse),
            (coarse / 48).to(left.dtype),
            rgb_phases(pixels, coarse),
            local_band(left, right, coarse),
            other_claims(probability.contiguous()),
        )
        # Concatenate along the contiguous channel dimension to avoid a layout conversion.
        joined = torch.cat([x.permute(0, 2, 3, 1) for x in cues], dim=3).permute(0, 3, 1, 2)
        readout = head(joined)
        _, coarse = moments.moment(logits, readout)
        disparity = plane_decode(coarse, None, readout[:, :163], height, width, 1.0)
        base = match_lookup(pixels, disparity, "stereo", table, 1.0)
        return correction.refine(post, pixels, base, ncc=True, gradient=True, sampling="lumacubic")

    return forward
