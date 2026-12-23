"""Shared fused forward pass and optional SurfRelay-F stages."""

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


def build_forward(network, head, table, state, *, stage="full", use_focus=True, fused=True):
    aggregation = network.base.cost_agg
    if fused:
        for encoder in (network.base.fnet, network.right):
            encoder.to(memory_format=torch.channels_last)
            mlp.install(encoder, use_spatial=True, encoder=True)
        aggregation.to(memory_format=torch.channels_last)
        mlp.install(aggregation, use_spatial=True)
        attention.install(aggregation)
    post = None
    if state is not None and stage != "base":
        post = refinement()
        post.load_state_dict(state, strict=True)
        post.eval().requires_grad_(False).cuda().half().to(memory_format=torch.channels_last)
    sharpen = state is not None and use_focus
    side = torch.cuda.Stream()

    def forward(pair, staged_right=None):
        height, width = pair.shape[1:3]
        pixels = pair
        if sharpen:
            gain = focus.strength(pair[0])
            pixels = torch.empty_like(pair)
            focus.filter_view(pair[0], gain, pixels[0])
            if staged_right is None:
                focus.filter_view(pair[1], gain, pixels[1])
        if staged_right is None:
            images = native_input(network, pixels)
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            if staged_right is not None:
                # Capture the right transfer on the encoder stream, overlapping left inference.
                pair[1].copy_(staged_right, non_blocking=True)
                if sharpen:
                    focus.filter_view(pair[1], gain, pixels[1])
                right = network.right(native_input(network, pixels[1:]))
            else:
                right = network.right(images[1:])
        features = network.base.fnet(
            images[:1] if staged_right is None else native_input(network, pixels[:1])
        )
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
        if post is None:
            return base
        if stage == "propagation":
            from . import sparse

            return sparse.propagate(post.selector, pixels, base, post.threshold, post.gate)
        return correction.refine(
            post,
            pixels,
            base,
            ncc=True,
            gradient=True,
            sampling="lumacubic",
            propagate=stage == "full",
        )

    return forward
