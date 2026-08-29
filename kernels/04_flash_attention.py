"""
Kernel 4: FlashAttention forward (causal) — the capstone.

The problem with standard attention for sequence length N:
    S = Q @ K^T * scale        # N x N matrix -> VRAM  (16k tokens = 1GB per head!)
    P = softmax(S, causal)     # N x N matrix -> VRAM again
    O = P @ V
The N x N intermediates dominate memory and bandwidth. FlashAttention computes
the exact same O without EVER materializing S or P in VRAM.

The trick — ONLINE SOFTMAX: softmax normally needs the whole row (max, then
sum, then divide). But you can stream through the row in chunks, keeping three
running values per query:
    m = running max          (for numerical stability)
    l = running sum of exp   (the denominator, so far)
    acc = running weighted sum of V rows (the numerator, so far)
When a new chunk arrives with a bigger max, you rescale what you've
accumulated so far by exp(m_old - m_new) — as if you'd known the right max all
along. At the end, acc / l is exact softmax-weighted output. No approximation.

Layout: one program instance per (query block, batch*head). Each instance
holds its Q tile in registers and marches across K/V tiles. Causal masking
means query i only attends to keys <= i, so each program can skip all key
blocks past its own diagonal — half the work, for free.
"""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def flash_attn_fwd_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr,
    stride_qh, stride_qm,  # strides for (batch*head, seqpos); head_dim is contiguous
    stride_kh, stride_kn,
    stride_vh, stride_vn,
    stride_oh, stride_om,
    seq_len,
    scale,
    BLOCK_M: tl.constexpr,  # query rows per program
    BLOCK_N: tl.constexpr,  # key/value rows per inner step
    HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)   # which query block
    pid_h = tl.program_id(1)   # which (batch, head)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # my query positions
    offs_d = tl.arange(0, HEAD_DIM)

    # ---- load my Q tile once; it stays in registers for the whole kernel ----
    q_ptrs = q_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :]
    q = tl.load(q_ptrs, mask=offs_m[:, None] < seq_len, other=0.0)

    # ---- online-softmax running state (fp32, in registers) ----
    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)   # running max
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)                 # running denom
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)        # running numerator

    # causal: my queries end at row (pid_m+1)*BLOCK_M - 1, so no key block
    # beyond that can ever be visible. Skip them entirely.
    hi = (pid_m + 1) * BLOCK_M

    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)   # this step's key positions

        # ---- scores for this tile: (BLOCK_M, BLOCK_N), never leaves chip ----
        k_ptrs = k_ptr + pid_h * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :]
        k = tl.load(k_ptrs, mask=offs_n[:, None] < seq_len, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale

        # causal + bounds mask: kill scores where key > query or key off the end
        visible = (offs_m[:, None] >= offs_n[None, :]) & (offs_n[None, :] < seq_len)
        s = tl.where(visible, s, -float("inf"))

        # ---- online softmax update ----
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)          # rescale factor for old state
        p = tl.exp(s - m_new[:, None])       # this tile's unnormalized probs

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = v_ptr + pid_h * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :]
        v = tl.load(v_ptrs, mask=offs_n[:, None] < seq_len, other=0.0)
        acc += tl.dot(p.to(v.dtype), v)      # accumulate weighted V rows

        m_i = m_new

    # ---- finalize: divide by the true denominator ----
    acc = acc / l_i[:, None]

    o_ptrs = o_ptr + pid_h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :]
    tl.store(o_ptrs, acc.to(o_ptr.dtype.element_ty), mask=offs_m[:, None] < seq_len)

    # save logsumexp per query row — the backward pass will need it to
    # recompute P without re-running the softmax bookkeeping
    lse = m_i + tl.log(l_i)
    tl.store(lse_ptr + pid_h * seq_len + offs_m, lse, mask=offs_m < seq_len)


def flash_attention(q, k, v):
    """q, k, v: (batch, heads, seq_len, head_dim), fp16. Causal. Returns (o, lse)."""
    B, H, N, D = q.shape
    q, k, v = [t.reshape(B * H, N, D).contiguous() for t in (q, k, v)]
    o = torch.empty_like(q)
    lse = torch.empty((B * H, N), device=q.device, dtype=torch.float32)

    BLOCK_M, BLOCK_N = 64, 64
    grid = (triton.cdiv(N, BLOCK_M), B * H)
    flash_attn_fwd_kernel[grid](
        q, k, v, o, lse,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        o.stride(0), o.stride(1),
        N, 1.0 / math.sqrt(D),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D,
        num_warps=4, num_stages=3,
    )
    return o.reshape(B, H, N, D), lse.reshape(B, H, N)


def main():
    torch.manual_seed(0)
    device = "cuda"

    # --- correctness: judged against an fp32 reference, vs torch's kernel ---
    for B, H, N, D in [(1, 1, 64, 64), (2, 4, 128, 64), (1, 2, 1000, 64), (2, 12, 1024, 64)]:
        q, k, v = (torch.randn((B, H, N, D), device=device, dtype=torch.float16) for _ in range(3))

        ours, _ = flash_attention(q, k, v)
        theirs = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        truth = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=True
        )

        err_ours = (ours.float() - truth).abs().max().item()
        err_torch = (theirs.float() - truth).abs().max().item()
        assert err_ours <= err_torch * 2 + 1e-3, f"MISMATCH {(B, H, N, D)}: ours={err_ours} torch={err_torch}"
        print(f"[correctness] B={B} H={H:>2} N={N:>5} D={D}  err vs fp32: ours={err_ours:.2e}  torch={err_torch:.2e}  ok")

    # --- benchmark: GPT-2-ish and longer contexts ---
    print("\n[benchmark] causal attention fwd, fp16, B=4 H=12 D=64")
    print(f"  {'seq_len':>8}{'ours':>12}{'torch sdpa':>12}{'naive':>12}")
    for N in [1024, 2048, 4096, 8192]:
        B, H, D = 4, 12, 64
        q, k, v = (torch.randn((B, H, N, D), device=device, dtype=torch.float16) for _ in range(3))

        ms_ours = triton.testing.do_bench(lambda: flash_attention(q, k, v))
        ms_torch = triton.testing.do_bench(
            lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        )

        def naive():
            s = (q @ k.transpose(-2, -1)) / math.sqrt(D)
            mask = torch.triu(torch.ones(N, N, device=device, dtype=torch.bool), diagonal=1)
            s = s.masked_fill(mask, -float("inf"))
            return torch.softmax(s, dim=-1) @ v

        # naive materializes B*H*N*N scores — OOMs quickly, guard it
        try:
            ms_naive = triton.testing.do_bench(naive)
            naive_str = f"{ms_naive:>9.2f} ms"
        except torch.OutOfMemoryError:
            naive_str = "      OOM"

        print(f"  {N:>8}{ms_ours:>9.2f} ms{ms_torch:>9.2f} ms{naive_str:>12}")


if __name__ == "__main__":
    main()
