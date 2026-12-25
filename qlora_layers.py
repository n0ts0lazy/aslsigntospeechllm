"""Post-Base adapters. Nothing in the current trainer imports this module."""

import torch
from torch import nn
from torch.nn import functional as F

from qlora_memory import InputRows
from train_model import LoRA

WIDTH, INNER, RANK = 4096, 12288, 8
ALPHA, DROPOUT = 16, 0.05
TARGETS = ("gate_proj", "up_proj", "down_proj")
ADAPTER_COUNT = 32 * len(TARGETS) * RANK * (WIDTH + INNER)
PARENT_COUNT = 16_872_576


class Delta(nn.Module):
    """A and B remain distinct FP32 optimizer leaves for each projection."""

    def __init__(self, projection):
        super().__init__()
        kw = dict(bias=False, device=projection.weight.device, dtype=torch.float32)
        self.a = nn.Linear(projection.in_features, RANK, **kw)
        self.b = nn.Linear(RANK, projection.out_features, **kw)
        nn.init.zeros_(self.b.weight)

    def project(self, x):
        return self.a(F.dropout(x, DROPOUT, training=self.training))


def residual(base, z, b):
    """Express B @ z, scaling and the residual as a single addmm operation."""
    out = torch.addmm(base.reshape(-1, base.size(-1)), z.reshape(-1, RANK),
                      b.t(), alpha=ALPHA / RANK)
    return out.view_as(base)


class AdaptedMLP(nn.Module):
    def __init__(self, mlp, *, optimized):
        super().__init__()
        self.optimized = optimized
        self.act_fn = mlp.act_fn
        for name in TARGETS:
            setattr(self, name, getattr(mlp, name))
        self.delta = nn.ModuleDict({k: Delta(getattr(self, k)) for k in TARGETS})
        self._eval_weights = None

    def train(self, mode=True):
        # Never retain a cast from a different update, restore or validation pass.
        self._eval_weights = None
        return super().train(mode)

    @torch.no_grad()
    def _pack(self):
        gate, up, down = (self.delta[k] for k in TARGETS)
        # Only A shares an input in eval. B always expands its own rank-8 slice.
        return (torch.cat((gate.a.weight, up.a.weight)).bfloat16(),
                gate.b.weight.bfloat16(), up.b.weight.bfloat16(),
                down.a.weight.bfloat16(), down.b.weight.bfloat16())

    def _single(self, name, x):
        d = self.delta[name]
        z = d.project(x)
        base = getattr(self, name)(x)
        if self.optimized:
            return residual(base, z, d.b.weight)
        return base + (d.b(z) * (ALPHA / RANK)).to(base.dtype)

    def forward(self, x):
        if not self.optimized or self.training or torch.is_grad_enabled():
            # In particular the no-grad contrastive replay is still in train
            # mode. Its three independent dropout draws must match backward.
            gate = self._single("gate_proj", x)
            up = self._single("up_proj", x)
            return self._single("down_proj", self.act_fn(gate) * up)

        if self._eval_weights is None:
            self._eval_weights = self._pack()
        a, gate_b, up_b, down_a, down_b = self._eval_weights
        gate_z, up_z = F.linear(x, a).chunk(2, dim=-1)
        gate = residual(self.gate_proj(x), gate_z, gate_b)
        up = residual(self.up_proj(x), up_z, up_b)
        y = self.act_fn(gate) * up
        return residual(self.down_proj(y), F.linear(y, down_a), down_b)


def verify_targets(model):
    from bitsandbytes.nn import Linear4bit

    layers = model.decoder.layers
    if len(layers) != 32:
        raise ValueError("Expected 32 Qwen3.5 decoder blocks")
    seen = set()
    for i, layer in enumerate(layers):
        for name in TARGETS:
            p = getattr(layer.mlp, name)
            shape = (WIDTH, INNER) if name == "down_proj" else (INNER, WIDTH)
            if (not isinstance(p, Linear4bit) or p.bias is not None
                    or (p.out_features, p.in_features) != shape
                    or p.compute_dtype != torch.bfloat16 or not p.weight.is_cuda
                    or p.weight.requires_grad or p.weight.quant_state is None
                    or tuple(p.weight.quant_state.shape) != shape
                    or p.weight.quant_state.quant_type != "nf4"
                    or not p.weight.quant_state.nested or id(p.weight) in seen):
                raise ValueError(f"Unexpected packed weight at layer {i} {name}")
            seen.add(id(p.weight))
    expected = {f"decoder.layers.{i}.self_attn.{name}_proj"
                for i in range(3, 32, 4) for name in ("q", "v")}
    if {k for k, m in model.named_modules() if isinstance(m, LoRA)} != expected:
        raise ValueError("Unexpected parent attention adapters")


class StageModel(nn.Module):
    """Preserve the complete learned state through the existing Pilot save API."""

    def __init__(self, model, parent, *, optimized, cache_rows=0, probe=None):
        super().__init__()
        verify_targets(model)
        if (sum(t.numel() for t in parent.values()) != PARENT_COUNT or
                any(t.dtype != torch.float32 or t.device.type != "cpu" for t in parent.values())):
            raise ValueError("Expected the complete FP32 V2 Base adapter and visual state")
        model.restore_trainable(parent)
        before = probe(model) if probe is not None else None
        self.parent = parent
        self.model = model.requires_grad_(False)
        if cache_rows:
            model.decoder.embed_tokens = InputRows(
                model.decoder.embed_tokens, model.spatial.up.weight.device, cache_rows)
        for m in model.modules():
            if isinstance(m, LoRA):
                m.dropout.p = 0.0
        for layer in model.decoder.layers:
            layer.mlp = AdaptedMLP(layer.mlp, optimized=optimized)
        active = {k: p for k, p in model.named_parameters() if p.requires_grad}
        expected = {f"decoder.layers.{i}.mlp.delta.{key}.{leaf}.weight"
                    for i in range(32) for key in TARGETS for leaf in ("a", "b")}
        if set(active) != expected or sum(p.numel() for p in active.values()) != ADAPTER_COUNT:
            raise ValueError("Unexpected QLoRA trainable mask")
        if probe is not None and probe(model) != before:
            raise ValueError("Zero-initialized QLoRA changed V2 Base predictions")
        self.train()

    def forward(self, **kwargs):
        return self.model(**kwargs)

    @property
    def input_cache(self):
        table = self.model.decoder.embed_tokens
        return table if isinstance(table, InputRows) else None

    def target_logits(self, **kwargs):
        return self.model.target_logits(**kwargs)

    def generate(self, **kwargs):
        return self.model.generate(**kwargs)

    def trainable_state(self):
        # Stable original names let an exporter separate parent and child.
        return {**self.parent, **self.model.trainable_state()}

    def restore_trainable(self, state):
        if any(k not in state or state[k].dtype != t.dtype or not torch.equal(state[k], t)
               for k, t in self.parent.items()):
            raise ValueError("Checkpoint inherited different frozen weights")
        self.model.restore_trainable({k: v for k, v in state.items() if k not in self.parent})
        self.train(self.training)
