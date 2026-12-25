"""Local, process-scoped Qwen CUDA options. Does not change the vision cache worker."""
from importlib.metadata import distributions
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PACKAGES = ROOT / ".cache" / "fastpath-cu130"


def pilot_profile():
    return os.getenv("S2S_QWEN_PROFILE", "fused" if PACKAGES.is_dir() else "reference")


def activate(profile):
    """Select dependencies before Transformers binds its optional functions."""
    if profile == "reference":
        return
    if profile not in ("fla", "fused"):
        raise ValueError("Expected reference, fla or fused")
    if "transformers.models.qwen3_5.modeling_qwen3_5" in sys.modules:
        raise RuntimeError("Select the Qwen profile before loading the decoder")
    versions = {dist.name.lower().replace("_", "-"): dist.version
                for dist in distributions(path=[str(PACKAGES)])}
    for line in (ROOT / "requirements-fastpath.txt").read_text().splitlines():
        name, version = line.split("==")
        if versions.get(name) != version:
            raise RuntimeError(f"Missing {line} in {PACKAGES}")
    sys.path.insert(0, str(PACKAGES))
    cuda = PACKAGES / "triton/backends/nvidia"
    os.environ.update(CC=str(PACKAGES / "triton/runtime/tcc/tcc.exe"),
                      CUDA_PATH=str(cuda), CUDA_HOME=str(cuda),
                      TRITON_PTXAS_PATH=str(cuda / "bin/ptxas.exe"),
                      TRITON_CACHE_DIR=str(ROOT / ".cache/triton"),
                      TRITON_HOME=str(ROOT / ".cache/triton-home"), FLA_CACHE_RESULTS="1")


def configure_decoder(profile):
    if profile == "reference":
        return
    import triton
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    if triton.runtime.driver.active.get_current_target().backend != "cuda":
        raise RuntimeError("Triton CUDA is unavailable. Use the reference profile.")
    if profile == "fused":
        return install_conv(qwen)


def use_gpu_lookup(model, resources):
    """Move the frozen lookup after the rest of the decoder is resident."""
    resources.check()
    table = model.decoder.embed_tokens
    if table.weight.requires_grad:
        raise ValueError("Embedding table must remain frozen")
    table.cuda()
    resources.check()


def install_conv(qwen):
    """Use FLA's B,T,D Triton operations for the B,D,T Qwen CUDA interface."""
    from fla.modules.causal_conv1d import causal_conv1d, causal_conv1d_update
    import torch

    regular, step = qwen.causal_conv1d_fn, qwen.causal_conv1d_update
    chunk = qwen.torch_chunk_gated_delta_rule
    calls = {"prefill": 0, "decode": 0, "recurrent_verify": 0}

    def verify_chunk(query, key, value, **kwargs):
        # With one rollback position reserved, pair verification sends a single
        # cached position to the chunk kernel. Use the ordinary decode recurrence.
        if (query.shape[1] == 1 and kwargs.get("initial_state") is not None
                and not torch.is_grad_enabled() and kwargs.get("cu_seqlens") is None):
            calls["recurrent_verify"] += 1
            return qwen.torch_recurrent_gated_delta_rule(query, key, value, **kwargs)
        return chunk(query, key, value, **kwargs)

    def prefill(x, weight, bias=None, activation=None, dilation=1, **kwargs):
        if (not x.is_cuda or dilation != 1 or activation not in ("silu", "swish", None)
                or any(kwargs.get(k) is not None for k in ("seq_idx", "cu_seqlens", "cu_seq_lens_q"))):
            return regular(x, weight, bias, activation=activation, dilation=dilation, **kwargs)
        calls["prefill"] += 1
        y, _ = causal_conv1d(x.transpose(1, 2).contiguous(), weight=weight, bias=bias,
                             activation=activation, backend="triton")
        return y.transpose(1, 2)

    def update(x, state, weight, bias=None, activation=None):
        if (not x.is_cuda or x.shape[-1] != 1 or not state.is_contiguous()
                or state.shape != (*x.shape[:2], weight.shape[1]) or torch.is_grad_enabled()
                or activation not in ("silu", "swish", None)):
            return step(x, state, weight, bias, activation=activation)
        calls["decode"] += 1
        y, _ = causal_conv1d_update(x.transpose(1, 2), state, weight=weight, bias=bias, activation=activation)
        return y.transpose(1, 2)

    qwen.causal_conv1d_fn, qwen.causal_conv1d_update = prefill, update
    qwen.torch_chunk_gated_delta_rule = verify_chunk
    return calls
