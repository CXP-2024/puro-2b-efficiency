"""Zero-materialization Chunked Linear Cross-Entropy (BF16 & Rowwise FP8) for Megatron-Core.

Eliminates the massive [S*B, 151936] BF16 logits tensor (~2.5-5.0 GB per microbatch, ~10 GB
peak with softmax grads) AND optionally accelerates LM Head fwd+dgrad via native cuBLASLt
rowwise FP8 `torch._scaled_mm` while keeping wgrad in BF16/FP32 for zero quality loss.

Activated strictly via env var:
  PURO_CHUNKED_LM_CE=bf16   -> exact BF16 chunked linear + FP32 cross-entropy
  PURO_CHUNKED_LM_CE=fp8    -> rowwise FP8 fwd/dgrad + BF16 wgrad chunked linear + FP32 CE
  PURO_CHUNKED_LM_CHUNK=1024 (default chunk tokens)
"""

from __future__ import annotations

import os
import torch
import torch.nn.functional as F

FP8_MAX = 448.0


def _quantize_rowwise_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rowwise E4M3 quantization for 2D [M, K] tensor. Returns (x_fp8 [M, K], scale [M, 1] fp32)."""
    amax = x.detach().abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)
    scale = amax / FP8_MAX
    x_fp8 = (x.float() * (FP8_MAX / amax)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return x_fp8, scale


def _get_dummy_wgrad(shape, dtype, device):
    try:
        from transformer_engine.pytorch.module.base import get_dummy_wgrad
        return get_dummy_wgrad(list(shape), dtype)
    except Exception:
        return torch.empty(shape, dtype=dtype, device=device, requires_grad=False)


class _ChunkedLinearCEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,  # [S, B, H] bf16
        weight: torch.Tensor,         # [V, H] bf16
        labels: torch.Tensor,         # [B, S] int64
        chunk_size: int,
        use_fp8: bool,
    ) -> torch.Tensor:
        # Layout: align hidden [S, B, H] -> [B, S, H] -> [T, H], labels [B, S] -> [T]
        S, B, H = hidden_states.shape
        T = B * S
        h_2d = hidden_states.transpose(0, 1).contiguous().view(T, H)
        y_1d = labels.contiguous().view(T)

        loss_1d = torch.empty(T, dtype=torch.float32, device=hidden_states.device)

        if use_fp8:
            # Quantize W once for all chunks: W_fp8 [V, H] row-major -> W_fp8.t() [H, V] col-major!
            w_fp8, w_scale = _quantize_rowwise_fp8(weight)
            w_fp8_t = w_fp8.t()
            w_scale_t = w_scale.t()  # [1, V]
            with torch.no_grad():
                for start in range(0, T, chunk_size):
                    end = min(start + chunk_size, T)
                    h_c = h_2d[start:end]
                    h_fp8, h_scale = _quantize_rowwise_fp8(h_c)
                    logits_c = torch._scaled_mm(
                        h_fp8,
                        w_fp8_t,
                        scale_a=h_scale,
                        scale_b=w_scale_t,
                        out_dtype=torch.bfloat16,
                    )
                    loss_1d[start:end] = F.cross_entropy(
                        logits_c.float(), y_1d[start:end], reduction="none"
                    )
        else:
            with torch.no_grad():
                for start in range(0, T, chunk_size):
                    end = min(start + chunk_size, T)
                    logits_c = F.linear(h_2d[start:end], weight)
                    loss_1d[start:end] = F.cross_entropy(
                        logits_c.float(), y_1d[start:end], reduction="none"
                    )

        ctx.save_for_backward(hidden_states, weight, labels)
        ctx.chunk_size = chunk_size
        ctx.use_fp8 = use_fp8
        return loss_1d.view(B, S)

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        hidden_states, weight, labels = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        use_fp8 = ctx.use_fp8

        S, B, H = hidden_states.shape
        T = B * S
        h_2d = hidden_states.transpose(0, 1).contiguous().view(T, H)
        y_1d = labels.contiguous().view(T)
        gl_1d = grad_loss.contiguous().view(T)

        grad_h_2d = torch.empty_like(h_2d)

        # Megatron DDP main_grad compatibility (exact match with layers.py:581-612)
        use_main_grad = hasattr(weight, "main_grad") and weight.main_grad is not None
        if use_main_grad:
            grad_w_accum = weight.main_grad
        else:
            grad_w_accum = torch.zeros_like(weight, dtype=torch.float32)

        if use_fp8:
            # Quantize W once for fwd logits recompute AND once column-wise for dgrad!
            w_fp8, w_scale = _quantize_rowwise_fp8(weight)
            w_fp8_t = w_fp8.t()         # [H, V] col-major
            w_scale_t = w_scale.t()     # [1, V]

            w_t_contig = weight.t().contiguous()  # [H, V] row-major
            wt_fp8, wt_scale = _quantize_rowwise_fp8(w_t_contig)
            w_col_fp8 = wt_fp8.t()      # [V, H] col-major
            w_col_scale = wt_scale.t()  # [1, H]

        with torch.no_grad():
            for start in range(0, T, chunk_size):
                end = min(start + chunk_size, T)
                C = end - start
                h_c = h_2d[start:end]
                y_c = y_1d[start:end]
                gl_c = gl_1d[start:end]

                if use_fp8:
                    h_fp8, h_scale = _quantize_rowwise_fp8(h_c)
                    logits_c = torch._scaled_mm(
                        h_fp8,
                        w_fp8_t,
                        scale_a=h_scale,
                        scale_b=w_scale_t,
                        out_dtype=torch.bfloat16,
                    )
                else:
                    logits_c = F.linear(h_c, weight)

                # Exact FP32 softmax gradient in-place on [C, V]
                probs = F.softmax(logits_c.float(), dim=-1)
                idx = torch.arange(C, device=probs.device)
                valid_mask = y_c >= 0
                if valid_mask.all():
                    probs[idx, y_c] -= 1.0
                else:
                    probs[idx[valid_mask], y_c[valid_mask]] -= 1.0
                    probs[~valid_mask] = 0.0
                probs.mul_(gl_c.unsqueeze(1))
                dlogits_c = probs.to(hidden_states.dtype)

                # dgrad: [C, V] @ [V, H] -> [C, H]
                if use_fp8:
                    dl_fp8, dl_scale = _quantize_rowwise_fp8(dlogits_c)
                    grad_h_2d[start:end] = torch._scaled_mm(
                        dl_fp8,
                        w_col_fp8,
                        scale_a=dl_scale,
                        scale_b=w_col_scale,
                        out_dtype=hidden_states.dtype,
                    )
                else:
                    torch.matmul(dlogits_c, weight, out=grad_h_2d[start:end])

                # wgrad: [V, C] @ [C, H] -> accumulate in FP32/main_grad
                # BF16 matmul then add to FP32 buffer keeps high throughput and zero FP32 [V,H] copy
                dw_c = torch.matmul(dlogits_c.t(), h_c)
                grad_w_accum.add_(dw_c)

        grad_hidden = grad_h_2d.view(B, S, H).transpose(0, 1).contiguous()

        if use_main_grad:
            if hasattr(weight, "grad_added_to_main_grad"):
                weight.grad_added_to_main_grad = True
                grad_weight = _get_dummy_wgrad(weight.main_grad.shape, hidden_states.dtype, weight.device)
            else:
                grad_weight = None
        else:
            grad_weight = grad_w_accum.to(weight.dtype)

        return grad_hidden, grad_weight, None, None, None


def chunked_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    mode: str = "bf16",
    chunk_size: int | None = None,
) -> torch.Tensor:
    if chunk_size is None:
        chunk_size = int(os.environ.get("PURO_CHUNKED_LM_CHUNK", "1024"))
    use_fp8 = mode.lower() == "fp8"
    return _ChunkedLinearCEFunction.apply(hidden_states, weight, labels, chunk_size, use_fp8)


if __name__ == "__main__":
    # Quick numerical equivalence & speed micro-test on 1xGPU
    import time

    torch.manual_seed(42)
    device = "cuda"
    S, B, H, V = 4096, 4, 2048, 151936
    h0 = torch.randn(S, B, H, device=device, dtype=torch.bfloat16) * 0.5
    w0 = torch.randn(V, H, device=device, dtype=torch.bfloat16) * 0.02
    y = torch.randint(0, V, (B, S), device=device, dtype=torch.long)

    # Reference
    torch.cuda.reset_peak_memory_stats()
    h_ref = h0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    logits = F.linear(h_ref.transpose(0, 1).contiguous(), w_ref)
    loss_ref = F.cross_entropy(logits.view(-1, V).float(), y.view(-1), reduction="none").view(B, S)
    loss_ref.mean().backward()
    ref_mem = torch.cuda.max_memory_allocated() / 1e9
    del logits
    torch.cuda.empty_cache()

    for mode in ("bf16", "fp8"):
        torch.cuda.reset_peak_memory_stats()
        h = h0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        loss = chunked_linear_cross_entropy(h, w, y, mode=mode, chunk_size=1024)
        loss.mean().backward()
        mem = torch.cuda.max_memory_allocated() / 1e9
        l_err = (loss - loss_ref).abs().max().item()
        dh_err = (h.grad - h_ref.grad).float().norm().item() / (h_ref.grad.float().norm().item() + 1e-12)
        dw_err = (w.grad - w_ref.grad).float().norm().item() / (w_ref.grad.float().norm().item() + 1e-12)

        # Warmup & time
        for _ in range(3):
            h.grad = None; w.grad = None
            chunked_linear_cross_entropy(h, w, y, mode=mode, chunk_size=1024).mean().backward()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            h.grad = None; w.grad = None
            chunked_linear_cross_entropy(h, w, y, mode=mode, chunk_size=1024).mean().backward()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 100.0
        print(f"[{mode:4s}] peak_mem={mem:.2f} GB (ref={ref_mem:.2f} GB, saved={ref_mem-mem:.2f} GB) | "
              f"loss_max_err={l_err:.2e} | dh_rel={dh_err:.2e} | dw_rel={dw_err:.2e} | fwd+bwd={ms:.2f} ms")
