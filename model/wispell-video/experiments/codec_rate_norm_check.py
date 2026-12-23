"""Ablate 32-channel GroupNorm groups only. Uses the same seed/order as the rate sweep."""
import codec_rate_sweep as sweep

class GroupCheck(sweep.Lite):
    def __init__(self,rate):
        super().__init__(rate)
        for layer in self.modules():
            if isinstance(layer,sweep.nn.GroupNorm) and layer.num_channels==32:
                layer.num_groups=8

if __name__ == '__main__':
    sweep.Lite=GroupCheck
    sweep.main()
