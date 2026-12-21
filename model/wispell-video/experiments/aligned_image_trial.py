"""E control with the original aligned velocity, for checkpoint comparisons."""

import torch
from image_projection import Aligned as Aligned, ImageProjection
from spatial_flow_trial import TrialMedia, TrialField


class ImageField(ImageProjection, TrialField):
    pass


class AlignedMedia(TrialMedia):
    def __init__(self, arm, *, attention_residuals=True):
        assert arm == "E"
        super().__init__("B", attention_residuals=attention_residuals)
        with torch.random.fork_rng(devices=[]):
            self.reader.image_in = Aligned()
            self.visual.head.__class__ = ImageField
            self.visual.head.image_out = Aligned()

    def observed(self, kind, x, wave, valid):
        if kind != "image":
            return super().observed(kind, x, wave, valid)
        code = self.reader.image_in(self.visual.encode_target_grid(x).float())
        return code, code.new_zeros(len(code), dtype=torch.long)
