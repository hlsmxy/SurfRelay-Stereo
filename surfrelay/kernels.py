"""CUDA kernels for native-grid stereo matching, plane decoding and disparity lookup."""

import torch
import triton
import triton.language as tl

GROUPS = 4
OFFSETS = 7
BAND_CHANNELS = GROUPS * OFFSETS


@triton.jit
def _band(
    left,
    right,
    output,
    channels: tl.constexpr,
    height: tl.constexpr,
    width: tl.constexpr,
    left_c: tl.constexpr,
    left_y: tl.constexpr,
    left_x: tl.constexpr,
    right_c: tl.constexpr,
    right_y: tl.constexpr,
    right_x: tl.constexpr,
):
    columns = tl.program_id(0) * 16 + tl.arange(0, 16)
    row = tl.program_id(1)
    right_columns = tl.program_id(0) * 16 - 48 + tl.arange(0, 64)
    total = tl.full((16, 64), 0, tl.float32)
    for group in range(tl.cdiv(channels, 32)):
        indices = group * 32 + tl.arange(0, 32)
        lhs = tl.load(
            left + row * left_y + columns[:, None] * left_x + indices[None, :] * left_c,
            (columns[:, None] < width) & (indices[None, :] < channels),
            0,
        ).to(tl.float16)
        rhs = tl.load(
            right + row * right_y + right_columns[None, :] * right_x + indices[:, None] * right_c,
            (indices[:, None] < channels)
            & (right_columns[None, :] >= 0)
            & (right_columns[None, :] < width),
            0,
        ).to(tl.float16)
        total += tl.dot(lhs, rhs)
    disparity = columns[:, None] - right_columns[None, :]
    offset = (disparity * height + row) * width + columns[:, None]
    tl.store(
        output + offset,
        total / channels,
        (disparity >= 0) & (disparity < 48) & (columns[:, None] < width),
    )


def correlation(left, right):
    batch, channels, height, width = left.shape
    if batch != 1 or left.shape != right.shape or left.dtype != torch.float16:
        raise ValueError("batch-one paired half descriptors required")
    output = left.new_empty((1, 48, height, width))
    _band[(triton.cdiv(width, 16), height)](
        left, right, output, channels, height, width, *left.stride()[1:], *right.stride()[1:]
    )
    return output


@triton.jit
def _match_lookup(
    pixels,
    disparity,
    table,
    output,
    height: tl.constexpr,
    width: tl.constexpr,
    mode: tl.constexpr,
    strength: tl.constexpr,
    block: tl.constexpr,
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < height * width
    row, column = index // width, index % width
    predicted = tl.load(disparity + index, valid, 0)
    active = valid & (predicted > 0) & (predicted < 18) & (column >= predicted + 1.5)
    phase = tl.maximum(0, tl.minimum(71, (predicted * 4).to(tl.int32)))
    code = phase
    if mode != "phase":
        if tl.sum(active.to(tl.int32), 0) != 0:
            difference = tl.full((block,), 0, tl.float32)
            gradient = tl.full((block,), 0, tl.float32)
            product = tl.full((block,), 0, tl.float32)
            squared = tl.full((block,), 0, tl.float32)
            integer = tl.floor(predicted).to(tl.int32)
            fraction = predicted - integer
            for vertical in tl.static_range(-1, 2):
                for horizontal in tl.static_range(-1, 2):
                    yy = tl.maximum(0, tl.minimum(height - 1, row + 2 * vertical))
                    xx = tl.maximum(0, tl.minimum(width - 1, column + 2 * horizontal))
                    center = column + 2 * horizontal - integer
                    gray_left = tl.load(pixels + (yy * width + xx) * 3 + 1, active, 0).to(
                        tl.float32
                    )
                    start = pixels + ((height + yy) * width) * 3 + 1
                    r0 = tl.load(
                        start + 3 * tl.maximum(0, tl.minimum(width - 1, center - 2)), active, 0
                    ).to(tl.float32)
                    r1 = tl.load(
                        start + 3 * tl.maximum(0, tl.minimum(width - 1, center - 1)), active, 0
                    ).to(tl.float32)
                    r2 = tl.load(
                        start + 3 * tl.maximum(0, tl.minimum(width - 1, center)), active, 0
                    ).to(tl.float32)
                    r3 = tl.load(
                        start + 3 * tl.maximum(0, tl.minimum(width - 1, center + 1)), active, 0
                    ).to(tl.float32)
                    error = r2 + fraction * (r1 - r2) - gray_left
                    slope = 0.5 * ((r3 - r1) + fraction * ((r2 - r0) - (r3 - r1)))
                    difference += error
                    gradient += slope
                    product += error * slope
                    squared += slope * slope
            covariance = product / 9 - difference * gradient / 81
            variance = tl.maximum(0.0, squared / 9 - gradient * gradient / 81)
            shift = covariance / (variance + 16.0)
            cue = tl.where(
                variance < 16.0,
                0,
                1 + tl.minimum(8, tl.maximum(0, tl.floor(shift / 0.375 + 4.5).to(tl.int32))),
            )
            west = tl.load(disparity + row * width + tl.maximum(0, column - 2), active, 0)
            east = tl.load(disparity + row * width + tl.minimum(width - 1, column + 2), active, 0)
            north = tl.load(disparity + tl.maximum(0, row - 2) * width + column, active, 0)
            south = tl.load(disparity + tl.minimum(height - 1, row + 2) * width + column, active, 0)
            jump = tl.maximum(
                tl.maximum(tl.abs(west - predicted), tl.abs(east - predicted)),
                tl.maximum(tl.abs(north - predicted), tl.abs(south - predicted)),
            )
            code = (phase * 2 + (jump >= 0.75).to(tl.int32)) * 10 + cue
    if mode == "keys":
        tl.store(output + index, tl.where(active, code, -1), valid)
    else:
        delta = tl.load(table + code, active, 0)
        gate = tl.maximum(0.0, tl.minimum(1.0, (18.0 - predicted) / 6.0))
        corrected = predicted + gate * tl.maximum(-0.8 * predicted, strength * delta)
        tl.store(output + index, tl.where(active, corrected, predicted), valid)


def match_lookup(pixels, disparity, mode, table=None, strength=1.0):
    if mode not in ("keys", "phase", "stereo", "equal") or not disparity.is_contiguous():
        raise ValueError("invalid lookup mode or disparity layout")
    height, width = disparity.shape
    if pixels.shape != (2, height, width, 3) or not pixels.is_contiguous():
        raise ValueError("native paired RGB required")
    output = torch.empty_like(disparity, dtype=torch.int32 if mode == "keys" else torch.float32)
    _match_lookup[(triton.cdiv(disparity.numel(), 128),)](
        pixels,
        disparity,
        table if table is not None else disparity,
        output,
        height,
        width,
        mode,
        strength,
        128,
    )
    return output


@triton.jit
def _local_band(
    left,
    right,
    disparity,
    output,
    height: tl.constexpr,
    width: tl.constexpr,
    left_c: tl.constexpr,
    left_y: tl.constexpr,
    left_x: tl.constexpr,
    right_c: tl.constexpr,
    right_y: tl.constexpr,
    right_x: tl.constexpr,
    block: tl.constexpr,
):
    group = tl.program_id(1)
    cell = tl.program_id(0) * block + tl.arange(0, block)
    channel = tl.arange(0, 16)
    row, col = cell // width, cell % width
    in_grid = cell < height * width
    valid = in_grid[:, None] & (channel[None, :] < 10)
    coordinates = 10 * group + channel[None, :]
    source = tl.load(
        left + row[:, None] * left_y + col[:, None] * left_x + coordinates * left_c,
        valid,
        0,
    ).to(tl.float32)
    source_norm = tl.sum(source * source, 1)
    center = tl.floor(tl.load(disparity + cell, in_grid, 0) * 0.25 + 0.5).to(tl.int32)
    for offset in tl.static_range(7):
        shift = center + (offset - 3)
        match = col - shift
        visible = (match >= 0) & (shift >= 0)
        paired = tl.load(
            right + row[:, None] * right_y + match[:, None] * right_x + coordinates * right_c,
            valid & visible[:, None],
            0,
        ).to(tl.float32)
        norm = tl.sum(paired * paired, 1)
        score = tl.sum(source * paired, 1) * tl.rsqrt(source_norm * norm + 1.0e-6)
        tl.store(output + cell * 28 + group * 7 + offset, score, in_grid)


def local_band(left, right, disparity):
    if left.shape != right.shape or left.shape[:2] != (1, 40):
        raise ValueError("expected two 40-channel quarter-resolution descriptors")
    height, width = left.shape[-2:]
    if disparity.shape != (1, 1, height, width) or not disparity.is_contiguous():
        raise ValueError("disparity expectation must be contiguous and measured in native pixels")
    output = torch.empty(
        (1, BAND_CHANNELS, height, width),
        device=left.device,
        dtype=left.dtype,
        memory_format=torch.channels_last,
    )
    _local_band[(triton.cdiv(height * width, 32), GROUPS)](
        left, right, disparity, output, height, width, *left.stride()[1:], *right.stride()[1:], 32
    )
    return output


@triton.jit
def _right_load(posterior, occupancy, height: tl.constexpr, width: tl.constexpr):
    right = tl.program_id(0) * 32 + tl.arange(0, 32)
    row = tl.program_id(1)
    bins = tl.arange(0, 64)
    left = right[None, :] + bins[:, None]
    index = (bins[:, None] * height + row) * width + left
    probability = tl.load(posterior + index, (bins[:, None] < 48) & (left < width), 0)
    tl.store(occupancy + row * width + right, tl.sum(probability.to(tl.float32), 0), right < width)


@triton.jit
def _other_claims(
    posterior, occupancy, output, height: tl.constexpr, width: tl.constexpr, block: tl.constexpr
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    cells: tl.constexpr = height * width
    left = index % width
    target = left - index // cells
    row = (index // width) % height
    legal = (index < 48 * cells) & (target >= 0)
    probability = tl.load(posterior + index, legal, 0).to(tl.float32)
    load = tl.load(occupancy + row * width + target, legal, 0).to(tl.float32)
    rivals = tl.maximum(load - probability, 0.0)
    value = -tl.log(1.0 + 3.0 * rivals)
    tl.store(output + index, value, index < 48 * cells)


def other_claims(probability):
    if probability.shape[:2] != (1, 48) or not probability.is_contiguous():
        raise ValueError("competition expects a contiguous single-pair posterior")
    height, width = probability.shape[-2:]
    occupancy = probability.new_empty((height, width), dtype=torch.float32)
    features = torch.empty_like(probability, dtype=torch.float16)
    _right_load[(triton.cdiv(width, 32), height)](probability, occupancy, height, width)
    _other_claims[(triton.cdiv(features.numel(), 256),)](
        probability, occupancy, features, height, width, 256
    )
    return features


@triton.jit
def _input(
    pixels,
    output,
    means,
    stds,
    height: tl.constexpr,
    width: tl.constexpr,
    hp: tl.constexpr,
    wp: tl.constexpr,
    top: tl.constexpr,
    left: tl.constexpr,
    block: tl.constexpr,
):
    index = tl.program_id(0) * block + tl.arange(0, block)
    view = tl.program_id(1)
    channel = index % 3
    yy = tl.minimum(height - 1, tl.maximum(0, index // (wp * 3) - top))
    xx = tl.minimum(width - 1, tl.maximum(0, (index // 3) % wp - left))
    valid = index < hp * wp * 3
    value = tl.load(pixels + ((view * height + yy) * width + xx) * 3 + channel, valid, 0).to(
        tl.float32
    )
    mean = tl.load(means + channel)
    std = tl.load(stds + channel)
    tl.store(output + view * hp * wp * 3 + index, (value / 255.0 - mean) / std, valid)


def native_input(network, pixels):
    views = pixels.shape[0]
    height, width = pixels.shape[1:3]
    hp, wp = triton.cdiv(height, 32) * 32, triton.cdiv(width, 32) * 32
    images = torch.empty(
        (views, 3, hp, wp),
        device=pixels.device,
        dtype=torch.float16,
        memory_format=torch.channels_last,
    )
    _input[(triton.cdiv(hp * wp * 3, 512), views)](
        pixels,
        images,
        network.base.image_mean,
        network.base.image_std,
        height,
        width,
        hp,
        wp,
        (hp - height) // 2,
        (wp - width) // 2,
        512,
    )
    return images


@triton.jit
def _tile(
    pixels,
    coarse,
    output,
    height: tl.constexpr,
    width: tl.constexpr,
    padded_w: tl.constexpr,
    cells: tl.constexpr,
    top: tl.constexpr,
    left: tl.constexpr,
    block: tl.constexpr,
):
    cell = tl.program_id(0) * block + tl.arange(0, block)
    sample = tl.arange(0, 16)
    valid = cell < cells
    disp = tl.load(coarse + cell, valid, 0).to(tl.float32)
    xx = (cell % padded_w * 4 - left)[None, :] + (sample % 4)[:, None]
    yy = tl.maximum(
        0, tl.minimum(height - 1, (cell // padded_w * 4 - top)[None, :] + (sample // 4)[:, None])
    )
    base = pixels + (yy * width) * 3 + 1
    green = tl.load(base + 3 * tl.maximum(0, tl.minimum(width - 1, xx)), valid[None, :], 0).to(
        tl.float32
    )
    center = xx - tl.floor(disp[None, :]).to(tl.int32)
    fraction = disp - tl.floor(disp)
    prev = tl.load(
        base + height * width * 3 + 3 * tl.maximum(0, tl.minimum(width - 1, center - 3)),
        valid[None, :],
        0,
    ).to(tl.float32)
    for offset in tl.static_range(-2, 3):
        current = tl.load(
            base + height * width * 3 + 3 * tl.maximum(0, tl.minimum(width - 1, center + offset)),
            valid[None, :],
            0,
        ).to(tl.float32)
        difference = current + (prev - current) * fraction[None, :] - green
        bias = tl.sum(difference, 0) / 16
        cost = tl.sum(tl.abs(difference - bias[None, :]), 0) / 16
        tl.store(output + (offset + 2) * cells + cell, tl.minimum(3.0, cost / 16.0), valid)
        tl.store(
            output + (offset + 7) * cells + cell,
            tl.maximum(-3.0, tl.minimum(3.0, bias / 32.0)),
            valid,
        )
        prev = current


def tile_photo(pixels, coarse):
    height, width = pixels.shape[1:3]
    cells_y, cells_x = coarse.shape[-2:]
    top, left = (4 * cells_y - height) // 2, (4 * cells_x - width) // 2
    output = coarse.new_empty((1, 10, cells_y, cells_x), dtype=torch.float16)
    _tile[(triton.cdiv(cells_y * cells_x, 32),)](
        pixels,
        coarse.contiguous(),
        output,
        height,
        width,
        cells_x,
        cells_y * cells_x,
        top,
        left,
        32,
    )
    return output


@triton.jit
def _rgb_phases(
    pixels,
    output,
    height: tl.constexpr,
    width: tl.constexpr,
    qw: tl.constexpr,
    top: tl.constexpr,
    left: tl.constexpr,
    cells: tl.constexpr,
    block: tl.constexpr,
):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < cells * 48
    cell, phase = offset // 48, offset % 16
    row = tl.maximum(0, tl.minimum(height - 1, (cell // qw) * 4 + phase // 4 - top))
    col = tl.maximum(0, tl.minimum(width - 1, (cell % qw) * 4 + phase % 4 - left))
    value = tl.load(pixels + 3 * (row * width + col) + (offset % 48) // 16, valid, 0).to(tl.float32)
    tl.store(output + offset, value * (2.0 / 255.0) - 1.0, valid)


def rgb_phases(pixels, coarse):
    height, width = pixels.shape[1:3]
    qh, qw = coarse.shape[-2:]
    output = torch.empty(
        (1, 48, qh, qw),
        device=pixels.device,
        dtype=torch.float16,
        memory_format=torch.channels_last,
    )
    _rgb_phases[(triton.cdiv(output.numel(), 256),)](
        pixels,
        output,
        height,
        width,
        qw,
        (4 * qh - height) // 2,
        (4 * qw - width) // 2,
        qh * qw,
        256,
    )
    return output


@triton.jit
def _decode(
    coarse,
    mask,
    plane_values,
    output,
    height: tl.constexpr,
    width: tl.constexpr,
    hp: tl.constexpr,
    wp: tl.constexpr,
    top: tl.constexpr,
    left: tl.constexpr,
    msk: tl.constexpr,
    msy: tl.constexpr,
    msx: tl.constexpr,
    psk: tl.constexpr,
    psy: tl.constexpr,
    psx: tl.constexpr,
    strength: tl.constexpr,
    learned: tl.constexpr,
    block: tl.constexpr,
):
    pos = tl.program_id(0) * block + tl.arange(0, block)
    valid = pos < height * width
    yy, xx = pos // width + top, pos % width + left
    cy, cx = yy // 4, xx // 4
    phase = yy % 4 * 4 + xx % 4
    neighbor = tl.arange(0, 16)[:, None]
    dy, dx = neighbor // 3 - 1, neighbor % 3 - 1
    ny, nx = cy[None, :] + dy, cx[None, :] + dx
    use = (neighbor < 9) & valid[None, :]
    inside = use & (ny >= 0) & (nx >= 0) & (ny < hp) & (nx < wp)
    center = tl.load(coarse + ny * wp + nx, inside, 0).to(tl.float32)
    origin = plane_values + ny * psy + nx * psx
    base = tl.load(origin, inside, 0).to(tl.float32)
    slopex = tl.load(origin + psk, inside, 0).to(tl.float32)
    slopey = tl.load(origin + 2 * psk, inside, 0).to(tl.float32)
    disp = center + strength * (
        (9 if learned else 4) * (2 * tl.sigmoid(2 * base) - 1)
        + (xx % 4 - 1.5)[None, :] * (2 * tl.sigmoid(2 * slopex) - 1)
        + (yy % 4 - 1.5)[None, :] * (2 * tl.sigmoid(2 * slopey) - 1)
        - 4 * dx * (2 * tl.sigmoid(2 * slopex) - 1)
        - 4 * dy * (2 * tl.sigmoid(2 * slopey) - 1)
    )
    if learned:
        distance_x = (xx % 4 - 1.5)[None, :] - 4 * dx
        distance_y = (yy % 4 - 1.5)[None, :] - 4 * dy
        prior = tl.where(
            use, -0.08 * (distance_x * distance_x + distance_y * distance_y), -float("inf")
        )
    else:
        prior = 1.4 * tl.load(
            mask + neighbor * msk + yy[None, :] * msy + xx[None, :] * msx, use, -float("inf")
        ).to(tl.float32)
    origin = plane_values + cy * psy + cx * psx
    change = tl.load(origin[None, :] + (19 + 16 * neighbor + phase[None, :]) * psk, use, 0).to(
        tl.float32
    )
    weights = prior + (7.0 if learned else 2.5) * strength * (2 * tl.sigmoid(2 * change) - 1)
    weights = tl.exp(weights - tl.max(weights, 0)[None, :])
    residual = tl.load(origin + (3 + phase) * psk, valid, 0).to(tl.float32)
    value = tl.sum(weights * disp, 0) / tl.sum(weights, 0) + (
        2.0 if learned else 0.75
    ) * strength * (2 * tl.sigmoid(2 * residual) - 1)
    tl.store(output + pos, tl.maximum(0.0, value), valid)


def plane_decode(coarse, mask, params, height, width, strength):
    hp, wp = coarse.shape[-2:]
    output = coarse.new_empty((height, width), dtype=torch.float32)
    _decode[(triton.cdiv(output.numel(), 64),)](
        coarse.contiguous(),
        mask if mask is not None else coarse,
        params,
        output,
        height,
        width,
        hp,
        wp,
        (4 * hp - height) // 2,
        (4 * wp - width) // 2,
        *(mask.stride()[1:] if mask is not None else (0, 0, 0)),
        *params.stride()[1:],
        strength,
        mask is None,
        64,
    )
    return output
