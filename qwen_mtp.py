"""Frozen Qwen3.5 next-token draft block for verified single-prompt generation."""
import copy
import json

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open

from download_qwen import DEST


def load_draft(model, resources):
    """Reuse the target's compact lookup and output head. Load no second vocabulary."""
    from accelerate import init_empty_weights
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, Qwen3_5TextModel
    resources.check()
    if resources.free() < 3.5:
        raise MemoryError("No reserve for Qwen MTP")
    cfg = copy.deepcopy(model.decoder.config)
    if cfg.mtp_num_hidden_layers != 1 or cfg.mtp_use_dedicated_embeddings:
        raise ValueError("Expected one shared-embedding Qwen3.5 draft block")
    cfg.num_hidden_layers, cfg.layer_types = 1, ["full_attention"]
    with init_empty_weights(include_buffers=False):
        draft = Qwen3_5TextModel(cfg)
        draft.embed_tokens = nn.Identity()
        draft.fc = nn.Linear(cfg.hidden_size*2, cfg.hidden_size, bias=False)
        for name in ("pre_fc_norm_embedding", "pre_fc_norm_hidden"):
            setattr(draft, name, Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps))
    index = json.loads((DEST / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for shard in sorted({v for k, v in index.items() if k.startswith("mtp.")}):
        with safe_open(DEST / shard, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("mtp."):
                    tensors[k[4:]] = f.get_tensor(k)
    if any(x.dtype != torch.bfloat16 for x in tensors.values()):
        raise ValueError("Unexpected MTP precision")
    draft.load_state_dict(tensors, strict=True, assign=True)
    draft.requires_grad_(False).eval().cuda()
    resources.check()
    return draft


def predict(model, hidden):
    logits = model.head(hidden)[..., :model.text_rows]
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Invalid generation logits")
    return logits.argmax(-1)


@torch.inference_mode()
def generate(model, draft, input_ids, attention_mask, position_ids, features, grids,
             eos_token_id, max_new_tokens, guard, stats, *, serial=False):
    """One speculative token per turn. A rejected draft never enters the output."""
    if model.training or draft.training or len(input_ids) != 1 or not attention_mask.all():
        raise ValueError("Expected an unpadded eval prompt")
    if max_new_tokens < 1:
        return []
    stops = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id)
    guard()
    embeds = model.embed(input_ids, attention_mask, position_ids, features, grids)
    output = model.decoder(inputs_embeds=embeds, position_ids=position_ids,
                           attention_mask=attention_mask, use_cache=True)
    cache, hidden = output.cache, output.last_hidden_state
    if not serial:
        cache.activate_past_recording(recurrent_states_to_keep=1)
    pending = predict(model, hidden[:, -1:])
    tokens, draft_cache = [], None
    while len(tokens) < max_new_tokens:
        guard()
        token = pending.item()
        if token in stops:
            break
        tokens.append(token)
        if len(tokens) == max_new_tokens:
            break
        # Each target hidden state is paired with the embedding one position ahead.
        next_embed = model.lookup(pending)
        shifted = torch.cat((embeds[:, 1:], next_embed), dim=1)
        projected = draft.fc(torch.cat((draft.pre_fc_norm_embedding(shifted),
                                        draft.pre_fc_norm_hidden(hidden)), dim=-1))
        proposal = draft(inputs_embeds=projected, position_ids=position_ids,
                         attention_mask=attention_mask, cache=draft_cache, use_cache=True)
        draft_cache = proposal.cache
        candidate = predict(model, proposal.last_hidden_state[:, -1:])
        stats["proposed"] += 1
        embeds = next_embed if serial else torch.cat((next_embed, model.lookup(candidate)), dim=1)
        pos = position_ids[..., -1:] + 1
        position_ids = pos if serial else torch.cat((pos, pos+1), dim=-1)
        attention_mask = F.pad(attention_mask, (0, embeds.size(1)), value=1)
        output = model.decoder(inputs_embeds=embeds, position_ids=position_ids,
                               attention_mask=attention_mask, cache=cache, use_cache=True)
        cache, hidden = output.cache, output.last_hidden_state
        verified = predict(model, hidden)
        accepted = torch.equal(candidate, verified[:, :1])
        stats["accepted"] += int(accepted)
        if serial:
            pending = verified
        elif accepted:
            cache.crop(0)
            if candidate.item() in stops:
                break
            tokens.append(candidate.item())
            pending = verified[:, 1:]
        else:
            # Roll back attention KV, convolution and gated recurrent state together.
            cache.crop(-1)
            hidden, embeds = hidden[:, :1], embeds[:, :1]
            position_ids, attention_mask = pos, attention_mask[:, :-1]
            pending = verified[:, :1]
    return tokens
