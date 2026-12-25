"""One-batch lookahead for CPU prompt preparation and pinned copies to CUDA."""
from concurrent.futures import wait

import torch

from train_data import io_pool


def lookahead(source, prepare):
    """Keep the sampler on the caller. A single future can be ahead of the consumer."""
    with io_pool("ASL-upload", 1) as pool:
        pending = None
        try:
            for group in source:
                ready = pending.result() if pending is not None else None
                pending = pool.submit(prepare, group)
                if ready is not None:
                    yield ready
                del ready
            if pending is not None:
                yield pending.result()
        finally:
            # The next update replaces alignment.selected and alignment.probe.
            # Even an early close must finish the current window before reuse.
            if pending is not None and not pending.done() and not pending.cancel():
                wait([pending])


def tensors(batch):
    for value in batch.values():
        if torch.is_tensor(value):
            yield value
    yield from batch["features"]


def batches(groups, prompt, resources, upload, *, alignment=None):
    """Keep a normal CPU batch under memory pressure and defer its GPU copy."""
    from train_pilot import transfer

    @torch.no_grad()
    def prepare(group):
        batch = prompt.batch(group)
        if alignment is not None:
            wrong = alignment.negative(group)
            if wrong is not None:
                batch["negative_video"] = wrong
                if hasattr(alignment, "token_weights"):
                    batch["contrast_weights"] = alignment.token_weights(group[0].row, prompt, batch)
        count = int((batch["labels"] != -100).sum())
        if upload is None:
            return batch, count, None
        needed = sum(t.nbytes for t in tensors(batch))
        if min(resources.available(), resources.free()) * 2**30 < needed:
            return batch, count, None
        with torch.cuda.stream(upload):
            def copy(t):
                return t.pin_memory().to(upload.device, non_blocking=True)
            device = {k: copy(v) if torch.is_tensor(v) else v for k, v in batch.items()}
            device["features"] = [copy(x) for x in batch["features"]]
            return device, count, upload.record_event()

    stream = lookahead(groups, prepare) if upload is not None else map(prepare, groups)
    for batch, count, event in stream:
        resources.check()
        if event is None:
            batch = transfer(batch)
        else:
            current = torch.cuda.current_stream()
            current.wait_event(event)
            for tensor in tensors(batch):
                tensor.record_stream(current)
        yield batch, count
