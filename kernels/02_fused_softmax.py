"""
Kernel 2: fused row-wise softmax — the first real "why fusion wins" demo.

Naive softmax as separate ops:
    m = x.max(dim=1)          # read x, write m
    e = (x - m).exp()         # read x, read m, write e
    s = e.sum(dim=1)          # read e, write s
    out = e / s               # read e, read s, write out
Every intermediate makes a round trip through GDDR7.

Fused: each program instance loads ONE ROW into registers/SRAM once,
does max/exp/sum/divide entirely on-chip, writes the result once.
Memory traffic drops from ~4 passes over the data to 1 read + 1 write.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    x_ptr,
    out_ptr,
    n_cols,
    x_row_stride,
    out_row_stride,
    BLOCK_SIZE: tl.constexpr,  # smallest power of 2 >= n_cols
):
    # one program instance per row
    row = tl.program_id(0)

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    # load the whole row once; masked lanes get -inf so they can't win the max
    x = tl.load(x_ptr + row * x_row_stride + col_offsets, mask=mask, other=-float("inf"))

    # numerically-stable softmax, all on-chip
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    out = num / den

    tl.store(out_ptr + row * out_row_stride + col_offsets, out, mask=mask)


def fused_softmax(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    # bigger rows -> give the compiler more parallelism per program
    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 8192:
        num_warps = 16
    softmax_kernel[(n_rows,)](
        x, out, n_cols, x.stride(0), out.stride(0),
        BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps,
    )
    return out


def naive_softmax(x: torch.Tensor) -> torch.Tensor:
    """The unfused version: what you'd get chaining separate PyTorch ops."""
    m = x.max(dim=1, keepdim=True).values
    e = (x - m).exp()
    return e / e.sum(dim=1, keepdim=True)


def main():
    torch.manual_seed(0)
    device = "cuda"

    # --- correctness ---
    for shape in [(1, 1), (7, 33), (128, 1000), (1823, 781), (4096, 4096)]:
        x = torch.randn(shape, device=device)
        ours = fused_softmax(x)
        ref = torch.softmax(x, dim=1)
        max_err = (ours - ref).abs().max().item()
        assert torch.allclose(ours, ref, atol=1e-6), f"MISMATCH at {shape}"
        print(f"[correctness] shape={str(shape):>13}  max_abs_err={max_err:.2e}  ok")

    # --- benchmark: transformer-ish shape, 8k rows x 4k cols ---
    x = torch.randn(8192, 4096, device=device)
    gb = 2 * x.numel() * 4 / 1e9  # ideal traffic: one read + one write

    ms_fused = triton.testing.do_bench(lambda: fused_softmax(x))
    ms_naive = triton.testing.do_bench(lambda: naive_softmax(x))
    ms_torch = triton.testing.do_bench(lambda: torch.softmax(x, dim=1))

    def row(name, ms):
        print(f"  {name:<22}: {ms:.3f} ms  -> {gb / (ms / 1e3):>7.0f} GB/s effective")

    print(f"\n[benchmark] shape=(8192, 4096) float32, ideal traffic {gb:.2f} GB")
    row("triton fused (ours)", ms_fused)
    row("torch.softmax (fused)", ms_torch)
    row("naive unfused chain", ms_naive)
    print(f"\n  speedup vs naive chain: {ms_naive / ms_fused:.2f}x")


if __name__ == "__main__":
    main()
