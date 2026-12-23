"""Local disparity correction with a range-dependent gate and 25-way propagation."""

import torch
from torch import nn
from torch.nn import functional as F


class RelativeCurve(nn.Module):
    def __init__(self, logarithmic=False):
        super().__init__()
        self.logarithmic = logarithmic

    def forward(self, features):
        n, _, h, w = features.shape
        costs = features[:, :27].float().reshape(n, 9, 3, h, w)
        neg, center, pos = costs[:, :4].flip(1), costs[:, 4:5], costs[:, 5:]
        # Keep the center magnitude; use odd/even responses at matched offsets.
        if self.logarithmic:
            logs = torch.log(0.025 + costs.clamp_min(0))
            lo, mid, hi = logs[:, :4].flip(1), logs[:, 4:5], logs[:, 5:]
            slope = (hi - lo) * 0.25
            bend = (hi + lo - 2 * mid) * 0.25
        else:
            scale = 1 / (0.1 + neg + pos + 2 * center)
            slope = (pos - neg) * scale
            bend = (pos + neg - 2 * center) * scale
        encoded = torch.cat((slope, center, bend), dim=1).flatten(1, 2)
        return torch.cat((encoded.to(features.dtype), features[:, 27:]), dim=1).contiguous(
            memory_format=torch.channels_last
        )


class CoarseResidual(nn.Module):
    def __init__(self, deep=False):
        super().__init__()
        self.coarse = nn.Sequential(
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2),
            nn.SiLU(),
            *([CoarseResidual()] if deep else []),
            nn.Conv2d(32, 32, 3, padding=1),
        )

    def forward(self, x):
        # Crop the padded last row/column; resizing directly would shift odd grids.
        up = F.interpolate(self.coarse(x), scale_factor=2, mode="bilinear", align_corners=False)
        return x + up[..., : x.shape[-2], : x.shape[-1]]


class RangeReadout(nn.Module):
    def __init__(self, near, distant, transition, pixel_gate, caution):
        super().__init__()
        low, high = transition
        if not 0 < low < high <= 48:
            raise ValueError("invalid disparity transition")
        self.low, self.high = low, high
        self.pixel_gate = pixel_gate
        if not 0 <= caution <= 1:
            raise ValueError("invalid gate caution")
        self.caution = caution
        self.radius = near.radius
        self.near, self.distant = near, distant

    def forward(self, features):
        # Channel 27 is the predicted tile mean disparity divided by 48.
        mean = features[:, 27:28].float() * 48
        # The last 16 channels retain within-tile deviations clipped to +/-3 px.
        disparity = mean + features[:, 32:48] if self.pixel_gate else mean
        gate = ((self.high - disparity) / (self.high - self.low)).clamp(0, 1)
        near, distant = self.near(features), self.distant(features)
        gate = gate.to(features.dtype)
        mixed = torch.lerp(near, distant, gate)
        if self.caution:
            # Shift towards the lower disparity only in the overlap region.
            # g(1-g) <= min(g,1-g), so the result stays between the logits.
            mixed = mixed - self.caution * gate * (1 - gate) * (near - distant).abs()
        return mixed


class Selector(nn.Module):
    wide = True

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU())
        self.rank = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, data):
        local = self.encode(data)
        anchor = local[:, :1].expand_as(local)
        context = local.mean(1, keepdim=True).expand_as(local)
        return self.rank(torch.cat((local, anchor, context), 2))


def branch():
    model = nn.Sequential(
        RelativeCurve(),
        nn.Conv2d(48, 32, 1),
        nn.SiLU(),
        nn.Conv2d(32, 32, 3, padding=1),
        nn.SiLU(),
        CoarseResidual(deep=True),
        nn.Conv2d(32, 32, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(32, 16, 1),
    )
    model.radius = 1.5
    return model


def refinement():
    model = RangeReadout(branch(), branch(), (5.0, 13.0), pixel_gate=True, caution=0.5)
    model.selector = Selector()
    model.threshold = 0.0
    model.gate = 16
    return model
