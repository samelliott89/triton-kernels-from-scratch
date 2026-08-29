"""
Kernel 7: fused cross-entropy over a GPT-2-sized vocabulary (~50k).

    loss_i = logsumexp(logits_i) - logits_i[target_i]

Why this deserves fusion: the logits are (batch*seq, vocab) — for GPT-2 at
batch 8 x seq 1024 x vocab 50257 that's ~800 MB in fp16, the biggest tensor
in the whole model. The textbook path (log_softmax then gather) materializes
a SECOND ~800 MB tensor. We never do: the forward streams each row through
registers in chunks, keeping only the online max/sum — the exact same
running-(m, s) trick as FlashAttention, minus the V accumulator — and stores
just TWO floats per row (loss and lse).

A vocab row (50257) is too big for one block of registers, so unlike the
fused softmax (kernel 02) we can't load the row whole. Chunked streaming
with online rescaling is the general form of that kernel.

Backward is a one-liner per element, given the saved lse:
    dlogits_ij = (softmax_ij - onehot_ij) * dloss_i
               = exp(logits_ij - lse_i) * dloss_i   (- dloss_i at the target)
computed straight into the gradient buffer, no intermediates.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def ce_fwd_kernel(
    x_ptr, tgt_ptr, loss_ptr, lse_ptr,
    stride, V,
    BLOCK: tl.constexpr,
):
    """One program per row: stream the vocab dimension, online logsumexp."""
    row = tl.program_id(0)

    m = -float("inf")   # running max (scalar)
    s = 0.0             # running sum of exp (scalar)
    for start in range(0, V, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row * stride + cols, mask=cols < V, other=-float("inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    lse = m + tl.log(s)

    tgt = tl.load(tgt_ptr + row)
    x_t = tl.load(x_ptr + row * stride + tgt).to(tl.float32)

    tl.store(loss_ptr + row, lse - x_t)
    tl.store(lse_ptr + row, lse)


@triton.jit
def ce_bwd_kernel(
    x_ptr, tgt_ptr, dloss_ptr, lse_ptr, dx_ptr,
    stride, V,
    BLOCK: tl.constexpr,
):
    """2D grid (row, vocab chunk): dlogits = (softmax - onehot) * dloss."""
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < V

    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    lse = tl.load(lse_ptr + row)
    dl = tl.load(dloss_ptr + row)
    tgt = tl.load(tgt_ptr + row)

    dx = tl.exp(x - lse) * dl
    dx = tl.where(cols == tgt, dx - dl, dx)

    tl.store(dx_ptr + row * stride + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class CrossEntropy(torch.autograd.Function):
    """Returns per-row losses (fp32); .mean() them for the training loss."""

    @staticmethod
    def forward(ctx, logits, targets):
        logits = logits.contiguous()
        M, V = logits.shape
        loss = torch.empty(M, device=logits.device, dtype=torch.float32)
        lse = torch.empty(M, device=logits.device, dtype=torch.float32)

        ce_fwd_kernel[(M,)](
            logits, targets, loss, lse, logits.stride(0), V,
            BLOCK=4096, num_warps=8,
        )
        ctx.save_for_backward(logits, targets, lse)
        return loss

    @staticmethod
    def backward(ctx, dloss):
        logits, targets, lse = ctx.saved_tensors
        M, V = logits.shape
        dx = torch.empty_like(logits)
        BLOCK = 4096
        ce_bwd_kernel[(M, triton.cdiv(V, BLOCK))](
            logits, targets, dloss.contiguous(), lse, dx, logits.stride(0), V,
            BLOCK=BLOCK, num_warps=8,
        )
        return dx, None


cross_entropy = CrossEntropy.apply


def main():
    torch.manual_seed(0)
    device = "cuda"
    F = torch.nn.functional

    # --- correctness (offset +20 stresses the online logsumexp stability) ---
    for M, V, dtype in [(128, 1000, torch.float32), (1823, 50257, torch.float16),
                        (4096, 50257, torch.float16)]:
        x0 = torch.randn((M, V), device=device, dtype=dtype) * 4 + 20
        tgt = torch.randint(V, (M,), device=device)

        def run(fn, dt):
            x = x0.detach().clone().to(dt).requires_grad_()
            fn(x).mean().backward()
            return x.grad

        torch_ce = lambda x: F.cross_entropy(x, tgt, reduction="none")
        g_ours, g_torch = run(lambda x: cross_entropy(x, tgt), dtype), run(torch_ce, dtype)
        g_truth = run(torch_ce, torch.float32)

        loss_err = (cross_entropy(x0, tgt) - torch_ce(x0.float())).abs().max().item()
        g_err = (g_ours.float() - g_truth).abs().max().item()
        g_err_t = (g_torch.float() - g_truth).abs().max().item()
        assert loss_err <= 1e-3, f"loss MISMATCH {(M, V)}: {loss_err}"
        assert g_err <= g_err_t * 2 + 1e-5, f"grad MISMATCH {(M, V)}: ours={g_err} torch={g_err_t}"
        print(f"[correctness] ({M:>5} x {V:>6}) {str(dtype):<14} "
              f"loss_err={loss_err:.2e}  dx_err={g_err:.2e} (torch {g_err_t:.2e})  ok")

    # --- benchmark: GPT-2 shape ---
    print("\n[benchmark] cross-entropy fwd+bwd, fp16 logits, vocab=50257")
    print(f"  {'rows':>8}{'ours':>12}{'torch':>12}")
    for M in [2048, 8192]:
        x = torch.randn((M, 50257), device=device, dtype=torch.float16, requires_grad=True)
        tgt = torch.randint(50257, (M,), device=device)
        ms_ours = triton.testing.do_bench(lambda: cross_entropy(x, tgt).mean().backward())
        ms_torch = triton.testing.do_bench(
            lambda: F.cross_entropy(x, tgt, reduction="none").mean().backward()
        )
        print(f"  {M:>8}{ms_ours:>9.3f} ms{ms_torch:>9.3f} ms")


if __name__ == "__main__":
    main()
