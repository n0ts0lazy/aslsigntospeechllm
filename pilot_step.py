"""The pilot's token-weighted update, shared with the disposable GPU benchmark."""
import torch
from pilot_preload import batches


def keep_activations(model, count):
    """Skip backward recomputation for the first N decoder blocks only."""
    layers = model.decoder.layers
    if not 0 <= count <= len(layers):
        raise ValueError("Invalid number of resident blocks")
    for i, layer in enumerate(layers):
        if not hasattr(layer, "_gradient_checkpointing_func"):
            raise RuntimeError("Initialize decoder activation checkpointing first")
        layer.gradient_checkpointing = i >= count


def update(model, optim, scheduler, groups, prompt, resources, upload, grad_clip, *,
           fused=False, mark=None, alignment=None, defer_record=False):
    params = [p for group in optim.param_groups for p in group["params"]]
    optim.zero_grad(set_to_none=True)
    n_tokens = 0
    weighted = 0.
    for batch, count in batches(groups, prompt, resources, upload, alignment=alignment):
        if mark:
            mark("forward")
        wrong = batch.pop("negative_video", None)
        if wrong is not None:
            loss = alignment.backward(model, batch, wrong, count)
            del wrong
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Invalid training loss")
            if mark:
                mark("backward")
            (loss * count).backward()
        weighted += loss.detach() * count if fused else loss.item() * count
        n_tokens += count
        del loss, batch
        if mark:
            mark("input")
        resources.check()
    if mark:
        mark("normalize_clip")
    grads = [p.grad for p in params]
    if not n_tokens or any(g is None for g in grads):
        raise RuntimeError("Missing targets or disconnected trainable parameter")
    if alignment is not None and hasattr(alignment, "penalize_loop"):
        alignment.penalize_loop(model, prompt)
    if fused:
        torch._foreach_div_(grads, n_tokens)
    else:
        for g in grads:
            g.div_(n_tokens)
    norm = torch.nn.utils.clip_grad_norm_(params, grad_clip, error_if_nonfinite=True)
    resources.check()
    if mark:
        mark("optimizer")
    optim.step()
    scheduler.step()
    if alignment is not None and not defer_record:
        alignment.record(scheduler.last_epoch, n_tokens, float(weighted) / n_tokens)
    if mark:
        mark("done")
    return float(weighted) / n_tokens, n_tokens, norm
