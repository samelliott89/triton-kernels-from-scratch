"""
Kernel 4b: FlashAttention backward (causal) — the hardest kernel of the set.

Forward was: S = scale * Q @ K^T, P = softmax(S) causal, O = P @ V.
Given dO (gradient flowing into O), calculus gives:

    dV = P^T @ dO
    dP = dO @ V^T
    dS = P * (dP - delta)      # softmax Jacobian, row-wise
    dQ = scale * dS @ K
    dK = scale * dS^T @ Q

where delta_i = sum_j P_ij * dP_ij  (one scalar per query row).

Two tricks make this "flash":

1. RECOMPUTATION. Every formula needs P — the N x N matrix we refused to
   store in the forward pass. We rebuild each tile on the fly:
        P = exp(scale * Q @ K^T - lse)
   This is why the forward saved lse = logsumexp per row: it lets us
   reconstruct any tile of P with one matmul + one exp, no online-softmax
   bookkeeping the second time around. Memory stays O(N), and the extra
   matmul is cheaper than the DRAM traffic of storing/reloading P would be.

2. THE DELTA SHORTCUT. delta_i looks like it needs a whole row of P, but
   substitute dP = dO @ V^T and it collapses:
        delta_i = sum_j P_ij (dO_i . V_j) = dO_i . (sum_j P_ij V_j) = dO_i . O_i
   A dot product of two things we already have. One tiny preprocessing
   kernel computes all deltas up front.

Parallelization: dK/dV and dQ want OPPOSITE loop orders. dK[j] sums over all
queries i >= j (causal); dQ[i] sums over all keys j <= i. So we run two main
kernels — one parallel over KEY blocks (accumulating dK, dV in registers),
one parallel over QUERY blocks (accumulating dQ) — and nobody ever needs
atomics: each program is the sole writer of its output tile.
"""

import importlib.util
import math
from pathlib import Path

import torch
import triton
import triton.language as tl

# the forward pass lives in 04_flash_attention.py (module names can't start
# with a digit, so import it by path)
_spec = importlib.util.spec_from_file_location(
    "flash_fwd", Path(__file__).with_name("04_flash_attention.py")
)
_fwd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fwd)
flash_attention_forward = _fwd.flash_attention


@triton.jit
def bwd_preprocess_kernel(
    o_ptr, do_ptr, delta_ptr,
    stride_oh, stride_om,
    seq_len,
    BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    """delta_i = dO_i . O_i for every query row — the softmax-Jacobian scalar."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask = offs_m[:, None] < seq_len

    ptrs = pid_h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :]
    o = tl.load(o_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(do_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)

    delta = tl.sum(o * do, axis=1)
    tl.store(delta_ptr + pid_h * seq_len + offs_m, delta, mask=offs_m < seq_len)


@triton.jit
def bwd_dkdv_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, dk_ptr, dv_ptr, lse_ptr, delta_ptr,
    stride_h, stride_n,   # all tensors share the same (B*H, N, D) contiguous layout
    seq_len,
    scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    """One program per KEY block: holds its K/V tiles (and dK/dV accumulators)
    in registers, marches DOWN the query blocks that can see it."""
    pid_n = tl.program_id(0)   # which key block is mine
    pid_h = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # my key positions
    offs_d = tl.arange(0, HEAD_DIM)

    kv_ptrs = pid_h * stride_h + offs_n[:, None] * stride_n + offs_d[None, :]
    kv_mask = offs_n[:, None] < seq_len
    k = tl.load(k_ptr + kv_ptrs, mask=kv_mask, other=0.0)
    v = tl.load(v_ptr + kv_ptrs, mask=kv_mask, other=0.0)

    dk = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)

    # causal: only queries at/after my first key row can attend to me.
    # (BLOCK_M == BLOCK_N so the diagonal lines up with a block boundary.)
    lo = pid_n * BLOCK_N

    for start_m in range(lo, seq_len, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)   # this step's query positions
        m_ptrs = pid_h * stride_h + offs_m[:, None] * stride_n + offs_d[None, :]
        m_mask = offs_m[:, None] < seq_len
        q = tl.load(q_ptr + m_ptrs, mask=m_mask, other=0.0)
        do = tl.load(do_ptr + m_ptrs, mask=m_mask, other=0.0)
        # out-of-bounds rows get lse=+inf -> exp(s - inf) = 0 -> they contribute nothing
        lse = tl.load(lse_ptr + pid_h * seq_len + offs_m,
                      mask=offs_m < seq_len, other=float("inf"))
        delta = tl.load(delta_ptr + pid_h * seq_len + offs_m,
                        mask=offs_m < seq_len, other=0.0)

        # recompute this tile of P — TRANSPOSED (keys x queries), since my
        # outputs dK, dV are indexed by key
        sT = tl.dot(k, tl.trans(q)) * scale            # (BLOCK_N, BLOCK_M)
        pT = tl.exp(sT - lse[None, :])
        visible = offs_m[None, :] >= offs_n[:, None]   # causal: query >= key
        pT = tl.where(visible, pT, 0.0)

        # dV = P^T @ dO  — accumulate my slice
        dv = tl.dot(pT.to(do.dtype), do, dv)

        # dS^T = P^T * (dP^T - delta), with dP^T = V @ dO^T
        dpT = tl.dot(v, tl.trans(do))                  # (BLOCK_N, BLOCK_M), fp32
        dsT = pT * (dpT - delta[None, :]) * scale

        # dK = dS^T @ Q  — accumulate my slice
        dk = tl.dot(dsT.to(q.dtype), q, dk)

    tl.store(dk_ptr + kv_ptrs, dk.to(dk_ptr.dtype.element_ty), mask=kv_mask)
    tl.store(dv_ptr + kv_ptrs, dv.to(dv_ptr.dtype.element_ty), mask=kv_mask)


@triton.jit
def bwd_dq_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, dq_ptr, lse_ptr, delta_ptr,
    stride_h, stride_n,
    seq_len,
    scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    """One program per QUERY block: mirror of the forward loop — marches
    across the key blocks left of its diagonal, accumulating dQ."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    m_ptrs = pid_h * stride_h + offs_m[:, None] * stride_n + offs_d[None, :]
    m_mask = offs_m[:, None] < seq_len
    q = tl.load(q_ptr + m_ptrs, mask=m_mask, other=0.0)
    do = tl.load(do_ptr + m_ptrs, mask=m_mask, other=0.0)
    lse = tl.load(lse_ptr + pid_h * seq_len + offs_m,
                  mask=offs_m < seq_len, other=float("inf"))
    delta = tl.load(delta_ptr + pid_h * seq_len + offs_m,
                    mask=offs_m < seq_len, other=0.0)

    dq = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    hi = (pid_m + 1) * BLOCK_M   # causal: no key past my diagonal
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kv_ptrs = pid_h * stride_h + offs_n[:, None] * stride_n + offs_d[None, :]
        kv_mask = offs_n[:, None] < seq_len
        k = tl.load(k_ptr + kv_ptrs, mask=kv_mask, other=0.0)
        v = tl.load(v_ptr + kv_ptrs, mask=kv_mask, other=0.0)

        # recompute P tile (queries x keys this time)
        s = tl.dot(q, tl.trans(k)) * scale             # (BLOCK_M, BLOCK_N)
        p = tl.exp(s - lse[:, None])
        visible = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < seq_len)
        p = tl.where(visible, p, 0.0)

        # dS = P * (dP - delta), with dP = dO @ V^T
        dp = tl.dot(do, tl.trans(v))                   # (BLOCK_M, BLOCK_N), fp32
        ds = p * (dp - delta[:, None]) * scale

        # dQ = dS @ K  — accumulate
        dq = tl.dot(ds.to(k.dtype), k, dq)

    tl.store(dq_ptr + m_ptrs, dq.to(dq_ptr.dtype.element_ty), mask=m_mask)


class FlashAttention(torch.autograd.Function):
    """Drop-in causal attention: FlashAttention forward + backward, all Triton."""

    @staticmethod
    def forward(ctx, q, k, v):
        o, lse = flash_attention_forward(q, k, v)
        ctx.save_for_backward(q, k, v, o, lse)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        B, H, N, D = q.shape

        # flatten to the same (B*H, N, D) contiguous layout the kernels expect
        q, k, v, o, do = [t.reshape(B * H, N, D).contiguous() for t in (q, k, v, o, do)]
        lse = lse.reshape(B * H, N)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        delta = torch.empty_like(lse)

        BLOCK_M, BLOCK_N = 64, 64
        scale = 1.0 / math.sqrt(D)

        bwd_preprocess_kernel[(triton.cdiv(N, 128), B * H)](
            o, do, delta, o.stride(0), o.stride(1), N,
            BLOCK_M=128, HEAD_DIM=D,
        )
        bwd_dkdv_kernel[(triton.cdiv(N, BLOCK_N), B * H)](
            q, k, v, do, dk, dv, lse, delta,
            q.stride(0), q.stride(1), N, scale,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D,
            num_warps=4, num_stages=3,
        )
        bwd_dq_kernel[(triton.cdiv(N, BLOCK_M), B * H)](
            q, k, v, do, dq, lse, delta,
            q.stride(0), q.stride(1), N, scale,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D,
            num_warps=4, num_stages=3,
        )
        return (dq.reshape(B, H, N, D), dk.reshape(B, H, N, D), dv.reshape(B, H, N, D))


flash_attention = FlashAttention.apply


def main():
    torch.manual_seed(0)
    device = "cuda"
    sdpa = torch.nn.functional.scaled_dot_product_attention

    # --- correctness: gradients judged against fp32 autograd ground truth ---
    for B, H, N, D in [(1, 1, 64, 64), (2, 4, 128, 64), (1, 2, 1000, 64), (2, 12, 1024, 64)]:
        qkv = [torch.randn((B, H, N, D), device=device, dtype=torch.float16) for _ in range(3)]
        do = torch.randn((B, H, N, D), device=device, dtype=torch.float16)

        def grads(attn_fn, dtype):
            t = [x.detach().clone().to(dtype).requires_grad_() for x in qkv]
            attn_fn(*t).backward(do.to(dtype))
            return [x.grad for x in t]

        ours = grads(flash_attention, torch.float16)
        theirs = grads(lambda q, k, v: sdpa(q, k, v, is_causal=True), torch.float16)
        truth = grads(lambda q, k, v: sdpa(q, k, v, is_causal=True), torch.float32)

        for name, g_ours, g_torch, g_truth in zip("QKV", ours, theirs, truth):
            err_ours = (g_ours.float() - g_truth).abs().max().item()
            err_torch = (g_torch.float() - g_truth).abs().max().item()
            assert err_ours <= err_torch * 2 + 5e-3, \
                f"MISMATCH d{name} {(B, H, N, D)}: ours={err_ours} torch={err_torch}"
            print(f"[correctness] B={B} H={H:>2} N={N:>5}  d{name} err vs fp32: "
                  f"ours={err_ours:.2e}  torch={err_torch:.2e}  ok")

    # --- benchmark: full forward+backward step ---
    print("\n[benchmark] causal attention fwd+bwd, fp16, B=4 H=12 D=64")
    print(f"  {'seq_len':>8}{'ours':>12}{'torch sdpa':>12}{'naive':>12}")
    for N in [1024, 2048, 4096, 8192]:
        B, H, D = 4, 12, 64
        qkv = [torch.randn((B, H, N, D), device=device, dtype=torch.float16,
                           requires_grad=True) for _ in range(3)]
        do = torch.randn((B, H, N, D), device=device, dtype=torch.float16)

        def naive_attn(q, k, v):
            s = (q @ k.transpose(-2, -1)) / math.sqrt(D)
            mask = torch.triu(torch.ones(N, N, device=device, dtype=torch.bool), diagonal=1)
            return torch.softmax(s.masked_fill(mask, -float("inf")), dim=-1) @ v

        def step(attn_fn):
            return lambda: attn_fn(*qkv).backward(do)

        ms_ours = triton.testing.do_bench(step(flash_attention))
        ms_torch = triton.testing.do_bench(step(lambda q, k, v: sdpa(q, k, v, is_causal=True)))
        try:
            ms_naive = triton.testing.do_bench(step(naive_attn))
            naive_str = f"{ms_naive:>9.2f} ms"
        except torch.OutOfMemoryError:
            naive_str = "      OOM"

        print(f"  {N:>8}{ms_ours:>9.2f} ms{ms_torch:>9.2f} ms{naive_str:>12}")


if __name__ == "__main__":
    main()
