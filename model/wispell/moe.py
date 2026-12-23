"""Sparse upcycling on Wispell's existing Qwen3 attention backbone."""

from copy import copy, deepcopy
from math import isfinite

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, Qwen3Config
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer,
    Qwen3ForCausalLM,
    Qwen3MLP,
    Qwen3Model,
    Qwen3PreTrainedModel,
)
from transformers.utils.generic import OutputRecorder, can_return_tuple


class WispellMoeConfig(Qwen3Config):
    model_type = "wispell_moe"

    def __init__(self, num_experts=10, num_expert_groups=1, router_bias_update_rate=0.001,
                 dense_prefix_layers=0, router_standardize_from=None, **kwargs):
        super().__init__(**kwargs)
        if type(num_experts) is not int or num_experts < 2:
            raise ValueError("num_experts must be an integer of at least two")
        if not isfinite(router_bias_update_rate) or router_bias_update_rate < 0:
            raise ValueError("router_bias_update_rate must be finite and nonnegative")
        if type(num_expert_groups) is not int or num_expert_groups < 1:
            raise ValueError("num_expert_groups must be a positive integer")
        if num_experts % num_expert_groups or num_experts // num_expert_groups < 2:
            raise ValueError("expert groups must each contain the same number of experts, at least two")
        if self.intermediate_size % num_expert_groups:
            raise ValueError("intermediate_size must be divisible by num_expert_groups")
        if type(dense_prefix_layers) is not int or not 0 <= dense_prefix_layers < self.num_hidden_layers:
            raise ValueError("dense_prefix_layers must leave at least one routed layer")
        self.dense_prefix_layers = dense_prefix_layers
        self.num_experts = num_experts
        self.num_expert_groups = num_expert_groups
        self.router_bias_update_rate = router_bias_update_rate
        if router_standardize_from is not None and (
            type(router_standardize_from) is not int
            or not dense_prefix_layers <= router_standardize_from < self.num_hidden_layers
        ):
            raise ValueError("router_standardize_from must be a zero-based routed layer index")
        self.router_standardize_from = router_standardize_from


class RoutedMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.groups = config.num_expert_groups
        self.experts_per_group = config.num_experts // self.groups
        expert_config = copy(config)
        expert_config.intermediate_size //= self.groups
        self.experts = nn.ModuleList(Qwen3MLP(expert_config) for _ in range(config.num_experts))
        self.expert_backend = "eager"
        # Integer steps keep the balance state exact when the model is cast to BF16.
        self.register_buffer("expert_bias_steps", torch.zeros(config.num_experts, dtype=torch.long))
        self.bias_update_rate = config.router_bias_update_rate
        self.standardize = False

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        with torch.autocast(device_type=flat.device.type, enabled=False):
            scores = F.linear(flat.float(), self.gate.weight.float())
            affinity = scores.sigmoid()
        expert_count = len(self.experts)
        grouped_scores = scores.reshape(-1, self.groups, self.experts_per_group)
        if self.standardize:
            # Only dispatch changes. Keep the original straight-through gradient.
            with torch.no_grad(), torch.autocast(device_type=flat.device.type, enabled=False):
                ranked = F.layer_norm(grouped_scores, (self.experts_per_group,), eps=1e-5)
                corrected = ranked.flatten(1) + self.expert_bias_steps * self.bias_update_rate
        else:
            corrected = affinity + self.expert_bias_steps * self.bias_update_rate
        offsets = torch.arange(self.groups, device=flat.device) * self.experts_per_group
        natural = grouped_scores.argmax(dim=-1) + offsets
        dispatched = corrected.reshape_as(grouped_scores).argmax(dim=-1) + offsets

        # Unit weights preserve the sum of dense FFN slices after upcycling.
        # Their backward pass trains the gate through the uncorrected affinity.
        selected_weight = affinity.gather(1, dispatched)
        weight = 1 + (selected_weight - selected_weight.detach())
        routes = dispatched.flatten()
        order = routes.argsort()
        sorted_routes = routes.index_select(0, order)
        boundaries = torch.searchsorted(
            sorted_routes, torch.arange(1, expert_count + 1, device=flat.device), out_int32=True,
        )
        ordered = flat.index_select(0, order if self.groups == 1 else order // self.groups)
        if self.expert_backend == "grouped":
            from wispell.grouped_gemm import grouped_expert_mlp

            projected = grouped_expert_mlp(ordered, self.experts, boundaries)
        else:
            ends = [0, *boundaries.tolist()]
            projected = torch.cat([
                expert(ordered[start:stop])
                for expert, start, stop in zip(self.experts, ends[:-1], ends[1:], strict=True)
                if start != stop
            ])
        routed = flat.new_empty((len(routes), flat.shape[-1]))
        routed = routed.index_copy(0, order, projected.to(flat.dtype))
        if self.groups == 1:
            result = routed * weight.to(flat.dtype)
        else:
            result = (routed.view(len(flat), self.groups, -1) * weight.to(flat.dtype).unsqueeze(-1)).sum(dim=1)
        result = result.view_as(hidden_states)
        return result, (scores, natural, dispatched)


class WispellMoeDecoderLayer(Qwen3DecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        if layer_idx >= config.dense_prefix_layers:
            self.mlp = RoutedMLP(config)
            start = config.router_standardize_from
            self.mlp.standardize = start is not None and layer_idx >= start

    def forward(self, hidden_states, **attention_inputs):
        attention, _ = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states), **attention_inputs,
        )
        residual = hidden_states + attention
        update = self.mlp(self.post_attention_layernorm(residual))
        if isinstance(self.mlp, RoutedMLP):
            update = update[0]
        return residual + update


class WispellMoeModel(Qwen3Model):
    _can_record_outputs = {
        **Qwen3Model._can_record_outputs,
        "routing": OutputRecorder(RoutedMLP, index=1),
    }

    def __init__(self, config):
        super().__init__(config)
        self.layers = nn.ModuleList(
            WispellMoeDecoderLayer(config, index) for index in range(config.num_hidden_layers)
        )
        self.post_init()


class WispellMoeForCausalLM(Qwen3ForCausalLM):
    config_class = WispellMoeConfig
    _no_split_modules = ["WispellMoeDecoderLayer"]
    _can_compile_fullgraph = False

    def __init__(self, config):
        Qwen3PreTrainedModel.__init__(self, config)
        self.model = WispellMoeModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._route_counts = None
        self.post_init()

    @can_return_tuple
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
        inputs_embeds=None, labels=None, use_cache=None, cache_position=None, logits_to_keep=0,
        output_router_logits=False, wispell_packed_pretrain=False, **kwargs,
    ):
        track = self.training and labels is not None
        valid_mask = None
        if track and not wispell_packed_pretrain and attention_mask is not None and attention_mask.ndim == 2:
            valid_mask = attention_mask.reshape(-1).bool()
        supervised_mask = None
        if track:
            # Routing at position t can directly affect LM supervision at label t+1.
            supervised_mask = F.pad(labels[..., 1:].ne(-100), (0, 1), value=False).reshape(-1)
            if valid_mask is not None:
                supervised_mask = supervised_mask & valid_mask
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache,
            cache_position=cache_position, output_routing=track or output_router_logits,
            wispell_packed_pretrain=wispell_packed_pretrain, **kwargs,
        )
        selection = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(outputs.last_hidden_state[:, selection, :])
        if labels is not None and wispell_packed_pretrain and getattr(self, "use_row_ce", False):
            from wispell.row_ce import row_ce

            loss = row_ce(logits, labels, kwargs.get("num_items_in_batch"))
        else:
            loss = self.loss_function(logits, labels, self.vocab_size, **kwargs) if labels is not None else None
        routing = getattr(outputs, "routing", ())
        if track:
            if len(routing) != self.config.num_hidden_layers - self.config.dense_prefix_layers:
                raise RuntimeError("Missing expert routing records")
            self._track_routing(routing, valid_mask, supervised_mask)
        return MoeCausalLMOutputWithPast(
            loss=loss, logits=logits, past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions,
            router_logits=tuple(scores for scores, _, _ in routing) if output_router_logits else None,
        )

    @torch.no_grad()
    def _track_routing(self, routing, valid_mask, supervised_mask):
        counts = []
        experts = self.config.num_experts
        mask = torch.ones_like(supervised_mask) if valid_mask is None else valid_mask
        weights = torch.stack((mask, mask, supervised_mask)).long()
        weights = weights.repeat_interleave(self.config.num_expert_groups, dim=1)
        for _, natural, dispatched in routing:
            indices = torch.stack((natural, dispatched, dispatched)).flatten(1)
            counts.append(indices.new_zeros((3, experts)).scatter_add_(1, indices, weights))
        counts = torch.stack(counts)
        self._route_counts = counts if self._route_counts is None else self._route_counts + counts

    @torch.no_grad()
    def update_expert_bias(self, dispatched_counts):
        """Apply the same past-load feedback on every DDP replica."""
        if self.config.router_bias_update_rate:
            experts = self.config.num_experts
            directions = (dispatched_counts.sum(dim=-1, keepdim=True) - experts * dispatched_counts).sign()
            for layer, direction in zip(self.model.layers[self.config.dense_prefix_layers:], directions, strict=True):
                layer.mlp.expert_bias_steps.add_(direction)
                if layer.mlp.standardize:
                    # A common integer offset leaves every within-group margin intact.
                    steps = layer.mlp.expert_bias_steps.view(layer.mlp.groups, -1)
                    steps.sub_(steps.sum(1, keepdim=True).div(steps.size(1), rounding_mode="trunc"))

    def take_route_counts(self):
        counts, self._route_counts = self._route_counts, None
        return counts

    def parameter_counts(self):
        # ZeRO-3 leaves empty local placeholders for partitioned parameters.
        def count(module):
            return sum(getattr(p, "ds_numel", p.numel()) for p in module.parameters())

        total = count(self)
        per_expert = count(self.model.layers[-1].mlp.experts[0])
        inactive = per_expert * (self.config.num_hidden_layers - self.config.dense_prefix_layers) * (self.config.num_experts - self.config.num_expert_groups)
        return total, total - inactive


class _LegacyMoeConfig(WispellMoeConfig):
    """Dispatch pre-rename AutoConfig requests to the canonical model class."""

    model_type = "shiyan_moe"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        config = dict(config_dict, model_type=WispellMoeConfig.model_type)
        config["architectures"] = [WispellMoeForCausalLM.__name__]
        return WispellMoeConfig.from_dict(config, **kwargs)


def register_moe():
    AutoConfig.register(_LegacyMoeConfig.model_type, _LegacyMoeConfig, exist_ok=True)
    AutoConfig.register(WispellMoeConfig.model_type, WispellMoeConfig, exist_ok=True)
    AutoModelForCausalLM.register(WispellMoeConfig, WispellMoeForCausalLM, exist_ok=True)


def upcycle_dense(dense, *, num_experts=10, num_expert_groups=1, router_bias_update_rate=0.001, seed=44):
    if dense.config.model_type != "qwen3":
        raise ValueError("upcycling requires a dense Qwen3 model")
    fields = dense.config.to_dict()
    for key in ("model_type", "architectures", "_name_or_path"):
        fields.pop(key, None)
    config = WispellMoeConfig(
        **fields, num_experts=num_experts, num_expert_groups=num_expert_groups,
        router_bias_update_rate=router_bias_update_rate,
    )
    config._attn_implementation = dense.config._attn_implementation
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = WispellMoeForCausalLM(config)
    model.to(dtype=dense.dtype)
    weights = dense.state_dict()
    routers = set()
    for index in range(config.dense_prefix_layers, config.num_hidden_layers):
        prefix = f"model.layers.{index}.mlp."
        for name in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
            value = weights.pop(prefix + name)
            sections = value.chunk(num_expert_groups, dim=1 if name == "down_proj.weight" else 0)
            for expert in range(num_experts):
                section = expert // (num_experts // num_expert_groups)
                weights[f"{prefix}experts.{expert}.{name}"] = sections[section]
        routers.update((prefix + "gate.weight", prefix + "expert_bias_steps"))
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if set(missing) != routers or unexpected:
        raise RuntimeError(f"Unexpected parameter mapping: missing={missing}, unexpected={unexpected}")
    model.generation_config = deepcopy(dense.generation_config)
    return model
