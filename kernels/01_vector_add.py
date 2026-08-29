"""
Kernel 1: vector add — the "hello world" of GPU kernels.

The point here is the Triton programming model, not speed:
you write what ONE program instance (block of threads) does,
and the launch grid spawns thousands of them.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(
    x_ptr,  # pointer to first input vector
    y_ptr,  # pointer to second input vector
    out_ptr,  # pointer to output vector
    n_elements,  # total length of the vectors
    BLOCK_SIZE: tl.constexpr,  # how many elements each program instance handles
):
    # Which program instance am I? (like blockIdx.x in CUDA)
    pid = tl.program_id(axis=0)

    # This instance handles elements [pid*BLOCK, pid*BLOCK + BLOCK)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # The last block may hang off the end of the array — mask those lanes off
    mask = offsets < n_elements

    # HBM -> registers
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    # compute (in registers)
    out = x + y

    # registers -> HBM
    tl.store(out_ptr + offsets, out, mask=mask)


def vector_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = out.numel()
    # grid = how many program instances to launch
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    vector_add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out


def main():
    torch.manual_seed(0)
    device = "cuda"

    # --- correctness: compare against the trusted reference ---
    for n in [1, 97, 1024, 10_000, 1_000_003]:
        x = torch.randn(n, device=device)
        y = torch.randn(n, device=device)
        ours = vector_add(x, y)
        ref = x + y
        max_err = (ours - ref).abs().max().item()
        assert torch.allclose(ours, ref), f"MISMATCH at n={n}"
        print(f"[correctness] n={n:>9,}  max_abs_err={max_err:.2e}  ok")

    # --- benchmark: are we at memory bandwidth? ---
    n = 100_000_000  # 100M floats = 400 MB per tensor
    x = torch.randn(n, device=device)
    y = torch.randn(n, device=device)

    ms_triton = triton.testing.do_bench(lambda: vector_add(x, y))
    ms_torch = triton.testing.do_bench(lambda: x + y)

    # vector add moves 3 tensors through HBM: read x, read y, write out
    gb_moved = 3 * n * 4 / 1e9

    print(f"\n[benchmark] n={n:,} (float32, {gb_moved:.1f} GB moved per call)")
    print(f"  triton : {ms_triton:.3f} ms  -> {gb_moved / (ms_triton / 1e3):>7.0f} GB/s")
    print(f"  torch  : {ms_torch:.3f} ms  -> {gb_moved / (ms_torch / 1e3):>7.0f} GB/s")
    print("\n(Both should be near HBM bandwidth — this op is 100% memory-bound.")
    print(" Your RTX PRO 6000 Blackwell peaks around ~1.8 TB/s.)")


if __name__ == "__main__":
    main()
