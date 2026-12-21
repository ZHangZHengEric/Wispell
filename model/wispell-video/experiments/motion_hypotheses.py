"""Predict three alternative four-frame textures from the same observed packet and history."""

import torch
from torch import nn
from torch.nn import functional as F


class MotionHypotheses(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial_code = nn.Linear(2048, 24 * 9 * 16)
        self.image = nn.Sequential(nn.Conv2d(24, 32, 7, stride=4, padding=3), nn.SiLU())
        self.context = nn.Sequential(
            nn.Conv2d(32, 48, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.mix = nn.Sequential(
            nn.Conv2d(48 + 24, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.SiLU(),
        )
        self.fine = nn.Sequential(nn.Conv2d(64 + 32, 48, 3, padding=1), nn.SiLU())
        self.textures = nn.Sequential(
            nn.Conv2d(48, 3 * 4 * 3 * 16, 3, padding=1), nn.PixelShuffle(4)
        )
        self.router = nn.Conv2d(64, 3, 1)
        nn.init.normal_(self.textures[0].weight, std=0.001)
        nn.init.zeros_(self.textures[0].bias)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)

    def forward(self, previous, initial, code, stats):
        h, w = initial.shape[-2:]
        if h % 16 or w % 16:
            raise ValueError("full-image codec geometry must be aligned to 16 pixels")
        reference = previous[:, -1:]
        context = torch.cat(
            ((previous - reference) * 5, (initial - reference) * 5), 1
        ).flatten(1, 2)
        context = context.clone()
        context[:, 9:12] = (reference[:, 0] - 0.5) * 2
        fine = self.image(context)
        low = self.context(fine)
        condition = ((code - stats["mean"]) / stats["std"]).clamp(-8, 8)
        field = self.spatial_code(condition).reshape(len(code), 24, 9, 16)
        field = F.interpolate(
            field, size=low.shape[-2:], mode="bilinear", align_corners=False
        )
        shared = self.mix(torch.cat((low, field), 1))
        high = F.interpolate(
            shared, size=fine.shape[-2:], mode="bilinear", align_corners=False
        )
        offset = self.textures(self.fine(torch.cat((high, fine), 1))).float()
        return offset.reshape(len(code), 3, 4, 3, h, w), self.router(shared).float()


def route_weights(logits, hard):
    prob = logits.softmax(dim=1)
    if hard:
        index = prob.argmax(dim=1, keepdim=True)
        return torch.zeros_like(prob).scatter_(1, index, 1)
    return prob


def blend(candidates, weights):
    h, w = candidates.shape[-2:]
    weights = F.interpolate(weights, size=(h, w), mode="bilinear", align_corners=False)
    return (candidates * weights[:, :, None, None]).sum(1)


def target_route(decoded, gt):
    """Use true RGB for training labels and oracle scoring only. Select once per four frames."""
    residual = (decoded - gt[:, None]).abs().mean(dim=(2, 3))
    movement = gt.mean(2).diff(dim=1).abs().amax(dim=1, keepdim=True)
    importance = 1 + 4 * (
        movement / (movement.mean((-1, -2), keepdim=True) + 1e-4)
    ).clamp(max=4)
    cost = F.avg_pool2d(
        residual * importance, 32, stride=16, padding=8, count_include_pad=False
    )
    index = cost.argmin(dim=1, keepdim=True)
    return torch.zeros_like(cost).scatter_(1, index, 1)
