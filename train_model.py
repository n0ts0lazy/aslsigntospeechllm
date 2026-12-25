"""Frozen merged grids -> trainable local context -> compact Qwen3.5 decoder."""
import json

import torch
from torch import nn
from torch.nn import functional as F

MODEL_SETTINGS = dict(channels=960, rank=8, alpha=16, dropout=0.05, targets=["q_proj", "v_proj"],
                      mlp="double-nf4", attention="bf16", embedding="cpu-bf16")


class GridResidual(nn.Module):
    """Depthwise mixing on [frame pair, merged row, merged column, channel]."""

    def __init__(self, width, temporal, channels=960):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.down = nn.Linear(width, channels, bias=False)
        kernel = (3, 1, 1) if temporal else (1, 3, 3)
        self.mix = nn.Conv3d(channels, channels, kernel, groups=channels,
                             padding=tuple(k // 2 for k in kernel))
        self.up = nn.Linear(channels, width, bias=False)
        # Small nonzero output permits gradients through the entire block at step one.
        nn.init.normal_(self.up.weight, std=0.01 / channels**0.5)

    def forward(self, grid):
        x = self.down(self.norm(grid.float())).movedim(-1, 0)
        x = self.mix(x.unsqueeze(0)).squeeze(0).movedim(0, -1)
        return grid + self.up(F.silu(x)).to(grid.dtype)


class LoRA(nn.Module):
    """Keep trainable deltas separate from the packed base during recovery."""

    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        rank = MODEL_SETTINGS["rank"]
        self.scale = MODEL_SETTINGS["alpha"] / rank
        self.dropout = nn.Dropout(MODEL_SETTINGS["dropout"])
        self.a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        delta = self.b(self.a(self.dropout(x).float()))
        return self.base(x) + (delta * self.scale).to(x.dtype)


class CachedModel(nn.Module):
    def __init__(self, decoder, head, image_id, video_id, channels=MODEL_SETTINGS["channels"], text_rows=None):
        super().__init__()
        self.decoder = decoder.requires_grad_(False)
        self.head = head.requires_grad_(False)
        self.image_id, self.video_id = image_id, video_id
        self.text_rows = text_rows or head.out_features
        for layer, kind in zip(decoder.layers, decoder.config.layer_types, strict=True):
            if kind == "full_attention":
                attn = layer.self_attn
                for name in MODEL_SETTINGS["targets"]:
                    setattr(attn, name, LoRA(getattr(attn, name)))
        width = decoder.config.hidden_size
        device = next(decoder.layers[0].parameters()).device
        self.spatial = GridResidual(width, False, channels).to(device)
        self.temporal = GridResidual(width, True, channels).to(device)

    def trainable_state(self):
        return {k: p.detach().cpu().clone() for k, p in self.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def restore_trainable(self, state):
        params = {k: p for k, p in self.named_parameters() if p.requires_grad}
        if state.keys() != params.keys() or any(state[k].shape != p.shape for k, p in params.items()):
            raise ValueError("Incompatible trainable checkpoint")
        for k, p in params.items():
            p.copy_(state[k])

    def lookup(self, ids):
        table = self.decoder.embed_tokens
        return table(ids.to(table.weight.device)).to(self.spatial.up.weight.device)

    def embed(self, input_ids, attention_mask, position_ids, features, grids, bypass=False):
        if (input_ids.ndim != 2 or input_ids.shape != attention_mask.shape
                or position_ids.ndim != 3 or position_ids.shape[0] not in (3, 4)
                or position_ids.shape[1:] != input_ids.shape):
            raise ValueError("Expected aligned [B,S] IDs and masks and [3 or 4,B,S] positions")
        embedded = self.lookup(input_ids)
        visual = (input_ids == self.image_id) | (input_ids == self.video_id)
        rows = []
        for row, mask, active, x, grid in zip(embedded, visual, attention_mask, features, grids, strict=True):
            t, h, w = map(int, grid)
            shape = (t, h // 2, w // 2, row.size(-1))
            if (min(t, h, w) < 1 or h % 2 or w % 2 or x.shape != (t*h*w//4, shape[-1])
                    or mask.sum().item() != x.size(0) or not active[mask].all()):
                raise ValueError("Visual slots must match this clip's native merged grid")
            x = x.reshape(shape).to(row)
            if not bypass:
                x = self.temporal(self.spatial(x))
            rows.append(row.masked_scatter(mask[:, None], x))
        return torch.stack(rows)

    def forward(self, input_ids, attention_mask, position_ids, features, grids, labels, bypass=False,
                history_dropout=None):
        logits, targets = self.target_logits(input_ids, attention_mask, position_ids, features, grids,
                                             labels, bypass, history_dropout)
        return F.cross_entropy(logits.float(), targets)

    def target_logits(self, input_ids, attention_mask, position_ids, features, grids, labels, bypass=False,
                      history_dropout=None):
        """Share the exact teacher-forced projection between the pilot and parity check."""
        embeds = self.embed(input_ids, attention_mask, position_ids, features, grids, bypass)
        score = labels != -100
        if (labels.shape != input_ids.shape or score[:, 0].any() or not score.any()
                or (score & ~attention_mask.bool()).any() or not torch.equal(labels[score], input_ids[score])):
            raise ValueError("Expected unshifted target and EOS labels with -100 elsewhere")
        if self.training and history_dropout is not None:
            # Only a previous answer token used to predict a subsequent target is eligible.
            # Keep EOS, prompts, video and supervised labels intact. RNG is checkpointed.
            if history_dropout.shape != (len(labels),):
                raise ValueError("Expected one history dropout rate per clip")
            eligible = score[:, :-1] & score[:, 1:]
            hide = torch.rand(eligible.shape, device=labels.device) < history_dropout[:, None]
            embeds = embeds.masked_fill(F.pad(eligible & hide, (0, 1))[:, :, None], 0.)
        output = self.decoder(inputs_embeds=embeds, attention_mask=attention_mask,
                              position_ids=position_ids, use_cache=False)
        # Never project ignored video or prompt positions to the large vocabulary.
        selected = score[:, 1:]
        logits = self.head(output.last_hidden_state[:, :-1][selected])
        return logits, labels[:, 1:][selected]

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, position_ids, features, grids,
                 eos_token_id, max_new_tokens=64, bypass=False, guard=None, rerank=None):
        if self.training or input_ids.size(0) != 1 or not attention_mask.all():
            raise ValueError("Use eval mode and one unpadded prompt")
        embeds = self.embed(input_ids, attention_mask, position_ids, features, grids, bypass)
        cache, tokens = None, []
        stops = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id)
        for _ in range(max_new_tokens):
            if guard is not None:
                guard()
            output = self.decoder(inputs_embeds=embeds, attention_mask=attention_mask,
                                  position_ids=position_ids, cache=cache, use_cache=True)
            cache = output.cache
            logits = self.head(output.last_hidden_state[:, -1:])[..., :self.text_rows]
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite generation logits")
            next_id = logits.argmax(-1)
            token = next_id.item()
            if token in stops:
                break
            if rerank is not None:
                token = rerank(tokens, token, logits[0, 0])
                if token in stops:
                    break
                next_id.fill_(token)
            tokens.append(token)
            embeds = self.lookup(next_id)
            position_ids = position_ids[..., -1:] + 1
            attention_mask = F.pad(attention_mask, (0, 1), value=1)
        return tokens


def _compact_rows(source, rows, device):
    # Map only one original table at a time. Gather in chunks in compact ID order.
    result = torch.empty((rows.numel(), source.size(1)), device=device, dtype=torch.bfloat16)
    for dst, ids in zip(result.split(2048), rows.split(2048), strict=True):
        dst.copy_(source.index_select(0, ids))
    return result


class HostHead(nn.Linear):
    """Keep the unmodified BF16 output table resident in RAM during evaluation."""
    def forward(self, x):
        if torch.is_grad_enabled() or self.training or not x.is_cuda:
            raise RuntimeError("Offloaded head requires CUDA evaluation")
        return F.linear(x.to("cpu", self.weight.dtype), self.weight).to(x.device)


def load_model(vocab, guard=None, *, original_bf16=False, allowed_rows=None, evaluation=False):
    """Stream the pinned decoder. The full BF16 control is for evaluation only."""
    from accelerate import init_empty_weights
    from bitsandbytes.nn import Linear4bit, Params4bit
    from safetensors import safe_open
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5TextConfig
    from download_qwen import DEST, REV
    from train_vocab import TEXT_ROWS

    device = torch.device("cuda:0")

    def check():
        if guard is not None:
            guard()

    if (original_bf16 or evaluation) and torch.is_grad_enabled():
        raise ValueError("Baseline controls are evaluation-only")
    if json.loads((DEST.parent / "verified.json").read_text())["revision"] != REV:
        raise ValueError("Unverified Qwen revision")
    cfg = json.loads((DEST / "config.json").read_text())
    rows = torch.as_tensor(vocab.new_to_old, dtype=torch.long)
    text = Qwen3_5TextConfig(**cfg["text_config"])
    if rows.ndim != 1 or rows.unique().numel() != rows.numel() or rows.min() < 0 or rows.max() >= text.vocab_size:
        raise ValueError("Invalid compact vocabulary")
    text.vocab_size = len(rows)
    text.eos_token_id = vocab.compact(text.eos_token_id)
    text._attn_implementation = "sdpa"
    check()
    # Keep nonpersistent rotary buffers real while constructing empty parameters.
    with init_empty_weights(include_buffers=False):
        decoder = Qwen3_5TextModel(text)
        head = (HostHead if original_bf16 else nn.Linear)(text.hidden_size, len(rows), bias=False)
    for module in decoder.modules():
        for name, buf in module.named_buffers(recurse=False):
            setattr(module, name, buf.to(device))
    weights = json.loads((DEST / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.language_model."
    pending = {prefix + k: p.shape for k, p in decoder.named_parameters()}
    pending["lm_head.weight"] = head.weight.shape
    for shard in sorted({weights[key] for key in pending}):
        with safe_open(DEST / shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key not in pending:
                    continue
                expected = pending.pop(key)
                if key in ("lm_head.weight", prefix + "embed_tokens.weight"):
                    module = head if key == "lm_head.weight" else decoder.embed_tokens
                    check()
                    table = _compact_rows(f.get_tensor(key), rows, device if module is head and not original_bf16 else "cpu")
                    module.weight = nn.Parameter(table, False)
                    continue
                path, name = key.removeprefix(prefix).rsplit(".", 1)
                module = decoder.get_submodule(path)
                check()
                value = f.get_tensor(key)
                if value.shape != expected:
                    raise ValueError(f"Wrong tensor shape for {key}")
                # Leave recurrent scalar gates, convolution, norms and time constants native.
                if isinstance(module, nn.Linear) and ".mlp." in path:
                    if module.bias is not None or name != "weight":
                        raise ValueError(f"Unexpected projection {key}")
                    if original_bf16:
                        module.weight = nn.Parameter(value.to(device), False)
                        continue
                    packed = Linear4bit(module.in_features, module.out_features, bias=False,
                                        compute_dtype=torch.bfloat16, compress_statistics=True,
                                        quant_type="nf4", device="meta")
                    packed.weight = Params4bit(value, requires_grad=False, module=packed,
                                              compress_statistics=True, quant_type="nf4")
                    decoder.set_submodule(path, packed.to(device))
                else:
                    dtype = torch.float32 if name in ("A_log", "dt_bias") else torch.bfloat16
                    setattr(module, name, nn.Parameter(value.to(device, dtype), False))
                del value
    if pending:
        raise ValueError(f"Missing weights: {list(pending)}")
    check()
    decoder.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    return CachedModel(decoder, head, vocab.compact(cfg["image_token_id"]), vocab.compact(cfg["video_token_id"]),
                       text_rows=TEXT_ROWS if allowed_rows is None else allowed_rows)
