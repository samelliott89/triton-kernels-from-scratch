"""
Kernel 5: LayerNorm forward + backward.

Forward, per row of shape (n_cols,):
    mean = x.mean();  var = x.var();  rstd = 1/sqrt(var + eps)
    xhat = (x - mean) * rstd
    y = xhat * w + b
One program per row, like the fused softmax. We also SAVE mean and rstd
(two floats per row) so the backward can rebuild xhat with one subtract and
one multiply instead of re-reducing — the same "stash the cheap summary,
recompute the big thing" pattern as FlashAttention's lse.

Backward is the interesting part, because it needs TWO opposite
parallelizations:

    dx[i, :]  depends only on row i        -> parallelize over ROWS
    dw[j], db[j] sum over ALL rows          -> reduction ACROSS rows

For dx (per row, from the chain rule through mean and var):
    dxhat = dy * w
    dx = rstd * (dxhat - mean(dxhat) - xhat * mean(dxhat * xhat))

For dw/db we flip the grid: each program owns a BLOCK of COLUMNS and
marches DOWN the rows, accumulating dw = sum(dy * xhat) and db = sum(dy)
for its columns in registers. Same "each program is the sole writer of its
output" trick as the attention backward — no atomics needed.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def ln_fwd_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr, mean_ptr, rstd_ptr,
    stride, n_cols, eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols

    # math in fp32 regardless of storage dtype — variance of fp16 values
    # loses too many bits otherwise
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / n_cols
    diff = tl.where(mask, x - mean, 0.0)   # zero padding lanes so they don't pollute var
    var = tl.sum(diff * diff, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    xhat = diff * rstd

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = xhat * w + b

    tl.store(y_ptr + row * stride + cols, y.to(y_ptr.dtype.element_ty), mask=mask)
    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)


@triton.jit
def ln_bwd_dx_kernel(
    x_ptr, dy_ptr, w_ptr, dx_ptr, mean_ptr, rstd_ptr,
    stride, n_cols,
    BLOCK: tl.constexpr,
):
    """One program per row: dx via the LayerNorm Jacobian."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + row)
    rstd = tl.load(rstd_ptr + row)

    xhat = (x - mean) * rstd          # rebuilt from the saved summary — no reduction
    dxhat = tl.where(mask, dy * w, 0.0)

    c1 = tl.sum(dxhat, axis=0) / n_cols            # mean(dxhat)
    c2 = tl.sum(dxhat * xhat, axis=0) / n_cols     # mean(dxhat * xhat)
    dx = (dxhat - c1 - xhat * c2) * rstd

    tl.store(dx_ptr + row * stride + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit
def ln_bwd_dwdb_kernel(
    x_ptr, dy_ptr, dw_ptr, db_ptr, mean_ptr, rstd_ptr,
    stride, n_rows, n_cols,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Programs tile (column block x row group). First version used one
    program per column block — at hidden=768 that's 12 programs on a 188-SM
    GPU, 94% of the chip idle. So we ALSO split rows into GROUPS: program
    (pid_n, pid_g) accumulates every G-th chunk of rows into a partial
    buffer of shape (G, n_cols); a cheap sum(0) outside collapses it."""
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)
    G = tl.num_programs(1)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < n_cols

    dw = tl.zeros((BLOCK_N,), dtype=tl.float32)
    db = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for start in range(pid_g * BLOCK_M, n_rows, G * BLOCK_M):
        rows = start + tl.arange(0, BLOCK_M)
        row_mask = rows < n_rows
        mask = row_mask[:, None] & col_mask[None, :]

        x = tl.load(x_ptr + rows[:, None] * stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + rows[:, None] * stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(mean_ptr + rows, mask=row_mask, other=0.0)
        rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)

        xhat = (x - mean[:, None]) * rstd[:, None]
        dw += tl.sum(dy * xhat, axis=0)
        db += tl.sum(dy, axis=0)

    tl.store(dw_ptr + pid_g * n_cols + cols, dw, mask=col_mask)
    tl.store(db_ptr + pid_g * n_cols + cols, db, mask=col_mask)


class LayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, eps=1e-5):
        shape = x.shape
        x = x.reshape(-1, shape[-1]).contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        mean = torch.empty(M, device=x.device, dtype=torch.float32)
        rstd = torch.empty(M, device=x.device, dtype=torch.float32)

        BLOCK = triton.next_power_of_2(N)
        num_warps = 4 if BLOCK < 2048 else (8 if BLOCK < 8192 else 16)
        ln_fwd_kernel[(M,)](
            x, w, b, y, mean, rstd, x.stride(0), N, eps,
            BLOCK=BLOCK, num_warps=num_warps,
        )
        ctx.save_for_backward(x, w, mean, rstd)
        ctx.shape = shape
        return y.reshape(shape)

    @staticmethod
    def backward(ctx, dy):
        x, w, mean, rstd = ctx.saved_tensors
        M, N = x.shape
        dy = dy.reshape(M, N).contiguous()
        dx = torch.empty_like(x)

        BLOCK = triton.next_power_of_2(N)
        num_warps = 4 if BLOCK < 2048 else (8 if BLOCK < 8192 else 16)
        ln_bwd_dx_kernel[(M,)](
            x, dy, w, dx, mean, rstd, x.stride(0), N,
            BLOCK=BLOCK, num_warps=num_warps,
        )
        # two-stage reduction for dw/db: partials per row-group, then sum
        BLOCK_N, G = 64, 64
        part_dw = torch.empty((G, N), device=x.device, dtype=torch.float32)
        part_db = torch.empty((G, N), device=x.device, dtype=torch.float32)
        ln_bwd_dwdb_kernel[(triton.cdiv(N, BLOCK_N), G)](
            x, dy, part_dw, part_db, mean, rstd, x.stride(0), M, N,
            BLOCK_M=32, BLOCK_N=BLOCK_N,
        )
        dw = part_dw.sum(0).to(w.dtype)
        db = part_db.sum(0).to(w.dtype)
        return dx.reshape(ctx.shape), dw, db, None


layernorm = LayerNorm.apply


def main():
    torch.manual_seed(0)
    device = "cuda"
    F = torch.nn.functional

    # --- correctness ---
    for M, N in [(7, 33), (128, 768), (1823, 781), (4096, 4096)]:
        for dtype in [torch.float32, torch.float16]:
            x0 = torch.randn((M, N), device=device, dtype=dtype)
            w0 = torch.rand(N, device=device, dtype=dtype)
            b0 = torch.rand(N, device=device, dtype=dtype)
            dy = torch.randn((M, N), device=device, dtype=dtype)

            def run(fn, dt):
                x, w, b = [t.detach().clone().to(dt).requires_grad_() for t in (x0, w0, b0)]
                fn(x, w, b).backward(dy.to(dt))
                return [x.grad, w.grad, b.grad]

            torch_ln = lambda x, w, b: F.layer_norm(x, (N,), w, b, 1e-5)
            ours = run(lambda x, w, b: layernorm(x, w, b, 1e-5), dtype)
            theirs = run(torch_ln, dtype)
            truth = run(torch_ln, torch.float32)

            for name, g_ours, g_torch, g_truth in zip(["dx", "dw", "db"], ours, theirs, truth):
                err_ours = (g_ours.float() - g_truth).abs().max().item()
                err_torch = (g_torch.float() - g_truth).abs().max().item()
                assert err_ours <= err_torch * 2 + 5e-4, \
                    f"MISMATCH {name} {(M, N, dtype)}: ours={err_ours} torch={err_torch}"
            # forward output check too
            y_ours = layernorm(x0, w0, b0, 1e-5)
            y_truth = torch_ln(x0.float(), w0.float(), b0.float())
            err_y = (y_ours.float() - y_truth).abs().max().item()
            err_yt = (torch_ln(x0, w0, b0).float() - y_truth).abs().max().item()
            assert err_y <= err_yt * 2 + 5e-4, f"MISMATCH y {(M, N, dtype)}"
            print(f"[correctness] ({M:>5} x {N:>5}) {str(dtype):<14} fwd+bwd ok")

    # --- benchmark: GPT-2-ish (batch*seq, hidden) ---
    print("\n[benchmark] LayerNorm fwd+bwd, fp16")
    print(f"  {'shape':<18}{'ours':>12}{'torch':>12}")
    for M, N in [(8192, 768), (8192, 1600), (16384, 4096)]:
        x = torch.randn((M, N), device=device, dtype=torch.float16, requires_grad=True)
        w = torch.rand(N, device=device, dtype=torch.float16, requires_grad=True)
        b = torch.rand(N, device=device, dtype=torch.float16, requires_grad=True)
        dy = torch.randn((M, N), device=device, dtype=torch.float16)

        ms_ours = triton.testing.do_bench(lambda: layernorm(x, w, b, 1e-5).backward(dy))
        ms_torch = triton.testing.do_bench(lambda: F.layer_norm(x, (N,), w, b, 1e-5).backward(dy))
        print(f"  {M:>6} x {N:<6}  {ms_ours:>9.3f} ms{ms_torch:>9.3f} ms")


if __name__ == "__main__":
    main()
