"""
Kernel 8: embedding forward (gather) + backward (scatter-add).

Forward is the easiest kernel in the project: out[i] = table[idx[i]].
One program per token, copy one row. Pure gather.

Backward is where something NEW happens: dtable[idx[i]] += dy[i].
Every occurrence of a token must add its gradient into the SAME row of the
table — "the" might appear 500 times in a batch, and 500 programs all want
to update row 262. Until now every kernel was arranged so each program was
the sole writer of its output ("flip the grid" in LayerNorm, two kernels in
attention backward). Here that's impossible: WHICH rows collide depends on
the data, not the grid.

The tool for data-dependent collisions is tl.atomic_add: the hardware
serializes conflicting updates to the same address (read-modify-write as one
indivisible step), so no update is lost. Two costs:
  1. contention — colliding updates queue up (fine here; even a very common
     token is a tiny fraction of all updates)
  2. nondeterminism — float addition isn't associative, and atomics arrive
     in whatever order the scheduler produces, so bit-exact results vary run
     to run. We accumulate in fp32, where the order-dependence is far below
     anything training can feel. (PyTorch's own embedding backward is
     nondeterministic on GPU for the same reason.)
"""

import torch
import triton
import triton.language as tl


@triton.jit
def emb_fwd_kernel(idx_ptr, table_ptr, out_ptr, D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                  # which token
    tok = tl.load(idx_ptr + pid)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    row = tl.load(table_ptr + tok * D + cols, mask=mask)
    tl.store(out_ptr + pid * D + cols, row, mask=mask)


@triton.jit
def emb_bwd_kernel(idx_ptr, dy_ptr, dtable_ptr, D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    tok = tl.load(idx_ptr + pid)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    dy = tl.load(dy_ptr + pid * D + cols, mask=mask, other=0.0).to(tl.float32)
    # collides with every other occurrence of this token -> must be atomic
    tl.atomic_add(dtable_ptr + tok * D + cols, dy, mask=mask)


class Embedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, indices, table):
        idx = indices.reshape(-1).contiguous()
        table = table.contiguous()
        V, D = table.shape
        out = torch.empty((idx.numel(), D), device=table.device, dtype=table.dtype)
        emb_fwd_kernel[(idx.numel(),)](idx, table, out, D, BLOCK=triton.next_power_of_2(D))
        ctx.save_for_backward(idx)
        ctx.table_shape, ctx.table_dtype = (V, D), table.dtype
        return out.reshape(*indices.shape, D)

    @staticmethod
    def backward(ctx, dy):
        (idx,) = ctx.saved_tensors
        V, D = ctx.table_shape
        dy = dy.reshape(-1, D).contiguous()
        # fp32 accumulator: atomic order is nondeterministic, so keep the
        # sums in a dtype where order barely matters
        dtable = torch.zeros((V, D), device=dy.device, dtype=torch.float32)
        emb_bwd_kernel[(idx.numel(),)](idx, dy, dtable, D, BLOCK=triton.next_power_of_2(D))
        return None, dtable.to(ctx.table_dtype)


embedding = Embedding.apply


def main():
    torch.manual_seed(0)
    device = "cuda"
    F = torch.nn.functional

    # --- correctness; vocab=50 forces MASSIVE collision counts on purpose ---
    for M, V, D, dtype in [(1000, 50, 64, torch.float32),
                           (8192, 50257, 768, torch.float32),
                           (8192, 50257, 768, torch.float16)]:
        idx = torch.randint(V, (M,), device=device)
        table0 = torch.randn((V, D), device=device, dtype=dtype)
        dy = torch.randn((M, D), device=device, dtype=dtype)

        def run(fn, dt):
            t = table0.detach().clone().to(dt).requires_grad_()
            fn(idx, t).backward(dy.to(dt))
            return t.grad

        g_ours = run(embedding, dtype)
        g_torch = run(lambda i, t: F.embedding(i, t), dtype)
        g_truth = run(lambda i, t: F.embedding(i, t), torch.float32)

        y_ok = torch.equal(embedding(idx, table0), F.embedding(idx, table0))  # gather is exact
        g_err = (g_ours.float() - g_truth).abs().max().item()
        g_err_t = (g_torch.float() - g_truth).abs().max().item()
        assert y_ok and g_err <= g_err_t * 2 + 1e-4, \
            f"MISMATCH {(M, V, D, dtype)}: ours={g_err} torch={g_err_t}"
        print(f"[correctness] M={M:>5} V={V:>6} D={D:>4} {str(dtype):<14} "
              f"fwd exact, dtable_err={g_err:.2e} (torch {g_err_t:.2e})  ok")

    # --- benchmark: GPT-2 shape ---
    print("\n[benchmark] embedding fwd+bwd, vocab=50257 dim=768 fp32")
    print(f"  {'tokens':>8}{'ours':>12}{'torch':>12}")
    for M in [8192, 32768]:
        idx = torch.randint(50257, (M,), device=device)
        t = torch.randn((50257, 768), device=device, requires_grad=True)
        dy = torch.randn((M, 768), device=device)
        ms_ours = triton.testing.do_bench(lambda: embedding(idx, t).backward(dy))
        ms_torch = triton.testing.do_bench(lambda: F.embedding(idx, t).backward(dy))
        print(f"  {M:>8}{ms_ours:>9.3f} ms{ms_torch:>9.3f} ms")


if __name__ == "__main__":
    main()
