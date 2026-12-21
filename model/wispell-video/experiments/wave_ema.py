"""A diagnostic moving average of the waveform head, separate from training."""

import torch


class WaveEMA:
    def __init__(self, head, step, decay=None, saved=None):
        if saved is not None:
            if saved["step"] != step or not 0 <= saved["start"] <= step:
                raise ValueError("wave average is not aligned to the checkpoint")
            if decay is not None and saved["decay"] != decay:
                raise ValueError("cannot change decay when resuming an average")
            decay = saved["decay"]
        if decay is None or not 0 < decay < 1:
            raise ValueError("expected a decay between zero and one")
        self.decay = decay
        self.start = saved["start"] if saved is not None else step
        self.step = step
        self.params = dict(head.named_parameters())
        values = saved["weights"] if saved is not None else self.params
        if not self.params or values.keys() != self.params.keys():
            raise ValueError("wave head parameter mismatch")
        self.weights = {}
        for name, p in self.params.items():
            if values[name].shape != p.shape:
                raise ValueError(f"wave head shape mismatch for {name}")
            self.weights[name] = (
                values[name].detach().to(p.device, torch.float32, copy=True)
            )

    @torch.no_grad()
    def update(self, step):
        if step != self.step + 1:
            raise ValueError("wave average requires consecutive updates")
        for name, p in self.params.items():
            self.weights[name].lerp_(p.detach().float(), 1 - self.decay)
        self.step = step

    def state_dict(self):
        return dict(
            decay=self.decay, start=self.start, step=self.step, weights=self.weights
        )


def apply_for_evaluation(head, state):
    if "wave_ema" not in state:
        raise ValueError("checkpoint has no stored waveform average")
    ema = WaveEMA(head, state["step"], saved=state["wave_ema"])
    if ema.step == ema.start:
        raise ValueError("wave average has not received any updates")
    head.load_state_dict(ema.weights)
