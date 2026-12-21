"""Matched 4096-D head experiments, including a time-trunk bypass control."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from head_factorial_models import planes, grid


class LocalEndpoint(nn.Module):
    """Single nonlinear endpoint readout at the original codec grid spacing."""

    def __init__(self, scale=0.08):
        super().__init__()
        self.scale = scale
        self.mix = nn.Conv2d(512, 512, 1, bias=False)
        self.out = nn.Conv2d(512, 256, 1, bias=False)
        # SiLU(s)-SiLU(-s)=s. At zero DiT output this recovers the spatial
        # features initially. Both projections are free to change thereafter.
        with torch.no_grad():
            eye = torch.eye(256)
            self.mix.weight.zero_()
            self.mix.weight[:256, :256, 0, 0] = eye
            self.mix.weight[256:, :256, 0, 0] = -eye
            self.mix.weight[:256, 256:, 0, 0] = 2 * eye
            self.out.weight[:, :, 0, 0] = torch.cat((eye, -eye), 1)

    def forward(self, spatial, raw):
        x = torch.cat((planes(spatial).float() / self.scale, planes(raw).float()), 1)
        y = self.out(F.silu(self.mix(x)))
        return grid(y.float() * self.scale, spatial.size(-1) // 256)


def select(x, idx):
    return x.index_select(-1, idx)


class SoundMap(nn.Module):
    """Audio code stays on the same coordinates. Learn only a small correction."""

    def __init__(self, idx):
        super().__init__()
        self.register_buffer("idx", idx.clone())
        self.correction = nn.Linear(4096, 2048, bias=False)
        nn.init.zeros_(self.correction.weight)

    def forward(self, x):
        return select(x, self.idx) + 0.01 * self.correction(x).float()


class PackSound(nn.Module):
    def forward(self, a):
        slots = a.unflatten(-1, (128, 16))
        return torch.cat((torch.zeros_like(slots), slots), -1).flatten(-2)


class PackedAV(nn.Module):
    def __init__(self, idx):
        super().__init__()
        self.sound = SoundMap(idx)
        self.expand = nn.Linear(16, 32, bias=False)
        with torch.no_grad():
            self.expand.weight.copy_(torch.eye(32, 16))

    def forward(self, v, a):
        visual = v.unflatten(-1, (128, 32))[..., :16]
        audio = a.unflatten(-1, (128, 16))
        return torch.cat((visual, audio), -1).flatten(-2)

    def picture(self, x):
        return self.expand(x.unflatten(-1, (128, 32))[..., :16]).flatten(-2).float()


def temporal_matrix(budget):
    """Orthonormal four-frame DCT rows, interleaved by channel, lowest first."""
    if len(budget) != 4 or not all(0 <= k <= 256 for k in budget):
        raise ValueError("Expected four valid channel counts")
    k = torch.arange(4).float()
    dct = torch.nn.functional.normalize(torch.cos((k + 0.5) * k[:, None] * math.pi / 4))
    channels = torch.eye(256)
    return torch.stack(
        [
            torch.outer(dct[band], channels[i]).flatten()
            for i in range(max(budget))
            for band, n in enumerate(budget)
            if i < n
        ]
    )


CELL_ARMS = (
    "frame_cell",
    "frame_local",
    "frame_rank",
    "frame_rank_motion",
    "frame_dense_av",
    "frame_feedback",
    "frame_rank_local",
    "frame_tiles",
    "frame_evidence",
    "frame_centered",
    "frame_rollout",
    "frame_audio",
    "frame_consistent",
    "frame_energy",
    "frame_motion",
    "frame_neighbor",
)
PAIR_ARMS = ("frame_sparse", *CELL_ARMS)
LIFT_ARMS = ("frame_lift", "frame_learned", *PAIR_ARMS)
REFINE_ARMS = ("frame_refine", *LIFT_ARMS)
DIRECT_ARMS = ("frame_direct", *REFINE_ARMS)

SPATIAL_ARMS = (
    "spatial",
    "aligned",
    "local_only",
    "sound_only",
    "aligned_motion",
    "frame_dit",
    "frame_balanced",
    "frame_velocity",
    "frame_cross",
    *DIRECT_ARMS,
)


class DirectCondition(nn.Module):
    """Keep the mixed pack interface without mixing, rescaling or detaching tokens."""

    scale = None
    bypass = True

    def forward(self, observed, modality, *, trace=None):
        if observed.shape != (len(modality), 4096):
            raise ValueError("Expected one 4096-D condition per media position")
        return observed


def motion_basis():
    # Nested allocations keep the first 16 rows usable for AV and 32 for silent
    # video. The rest of the trainable 256-row map starts with additional means.
    low = (8, 4, 2, 2)
    high = (16, 8, 4, 4)
    extra = [
        i >= low[band] for i in range(max(high)) for band, n in enumerate(high) if i < n
    ]
    return torch.cat(
        (
            temporal_matrix(low),
            temporal_matrix(high)[extra],
            temporal_matrix((240, 0, 0, 0))[16:],
        )
    )


def configure(net, arm="aligned"):
    if arm not in SPATIAL_ARMS:
        raise ValueError(f"Unknown spatial arm {arm}")
    if arm == "spatial":
        return
    # Build after the common model and avoid advancing its data/noise RNG.
    with torch.random.fork_rng(devices=[]):
        if arm in ("aligned", "aligned_motion", "local_only"):
            net.visual.head.local_endpoint = LocalEndpoint()
        if arm == "aligned_motion":
            # Match the singular values of the original mean and repeat maps.
            basis = motion_basis()
            with torch.no_grad():
                net.compress.weight.copy_(0.5 * basis)
                net.visual.head.expand.weight.copy_(2 * basis.T)
        if arm != "local_only":
            idx = torch.arange(4096).view(128, 32)[:, 16:].flatten()
            net.audio_in = PackSound()
            net.audio_out = SoundMap(idx)
            net.fusion = PackedAV(idx)
        if arm in (
            "frame_dit",
            "frame_balanced",
            "frame_velocity",
            "frame_cross",
            *DIRECT_ARMS,
        ):
            from native_grid_dit import install

            install(
                net, balanced=arm != "frame_dit", separate_tokens=arm == "frame_cross"
            )
            net.visual.head.velocity_objective = arm == "frame_velocity"
            if arm in DIRECT_ARMS:
                net.trunk = DirectCondition()
            if arm in REFINE_ARMS:
                from refinement_heads import install_refinement

                install_refinement(net)
            if arm in LIFT_ARMS:
                from lift_heads import install_lift

                install_lift(net)
            if arm in PAIR_ARMS:
                from sparse_heads import install_pairs

                install_pairs(net)
            if arm == "frame_learned":
                from learned_condition import install as install_learned

                install_learned(net)
            if arm in CELL_ARMS or arm == "frame_learned":
                net.visual.head.cell_weight = 2.0
                net.visual.head.cell_floor = 0.001
            if arm in ("frame_local", "frame_rank_local"):
                net.visual.head.core.remove_transformer()
            rank_motion = arm in (
                "frame_rank_motion", "frame_dense_av", "frame_rank_local", "frame_evidence", "frame_tiles",
                "frame_feedback",
            )
            if arm == "frame_motion" or rank_motion:
                from motion_condition import install_motion

                install_motion(net)
            if arm == "frame_rank" or rank_motion:
                from rank_condition import install_rank

                install_rank(net)
            if arm == "frame_dense_av":
                from dense_av import install as install_dense_av

                install_dense_av(net)
            if arm == "frame_tiles":
                from tile_transformer import install_tiles

                install_tiles(net)
            if arm == "frame_evidence":
                from rank_condition import CoefficientEvidence

                net.visual.head.use_evidence = True
                net.visual.head.core.blocks[0].evidence = CoefficientEvidence()
            if arm == "frame_rollout":
                net.visual.head.solver_training = True
            if arm == "frame_feedback":
                head = net.visual.head
                head.use_feedback = True
                head.solver_training = True
                head.core.blocks[0].feedback = nn.Linear(256, 512, bias=False)
            if arm in ("frame_centered", "frame_rollout"):
                net.visual.noise_std = 0.008
                net.visual.head.core.innovation_std = net.visual.noise_std
            if arm == "frame_neighbor":
                from refinement_heads import NeighbourBias

                net.visual.head.core.spatial_bias = NeighbourBias()
            if arm == "frame_energy":
                net.energy_weight = 1.0
            if arm == "frame_consistent":
                net.match_sound = True
            if arm == "frame_audio":
                # The direct codec objective still sees the unprocessed sound.
                # All 2048 audio values stay inside the existing 4096-D token.
                from refinement_heads import WaveHead

                net.wave_encoder = WaveHead()
