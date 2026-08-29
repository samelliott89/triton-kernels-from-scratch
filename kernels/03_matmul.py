"""
Kernel 3: tiled matmul C = A @ B — the first COMPUTE-bound kernel.

The problem: C[m, n] = sum_k A[m, k] * B[k, n]

Naive approach: each output element reads a full row of A and column of B
from DRAM -> every input byte is re-read thousands of times -> memory-bound
disaster.

Tiled approach: each program instance owns one BLOCK_M x BLOCK_N tile of C.
It marches along the K dimension in BLOCK_K-sized steps, staging a tile of A
and a tile of B in SRAM at each step, and accumulates the partial product in
registers. Each input tile is loaded from DRAM once but used by BLOCK_M (or
BLOCK_N) rows/cols of output -> arithmetic intensity goes way up -> tensor
cores stay fed.

    for k_step in range(K // BLOCK_K):          # the "outer product" march
        a_tile = load A[BLOCK_M, BLOCK_K]       # DRAM -> SRAM
        b_tile = load B[BLOCK_K, BLOCK_N]       # DRAM -> SRAM
        acc += a_tile @ b_tile                  # tensor cores, on-chip

Inputs are fp16 (what tensor cores eat), accumulation is fp32 (so error
doesn't blow up over 4096 additions) — the standard mixed-precision recipe.
"""

import torch
import triton
import triton.language as tl


# Autotune: try each config on first call for a given problem size, cache the
# winner. This is how you avoid hand-guessing tile shapes per GPU.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=4),
        # NARROW-N configs. Transformer linears are skinny: (16384 x 384) @
        # (384 x 1152), and the lm head is N=65. With BLOCK_N=128 an N=65
        # problem wastes half of every tile. Small-N tiles fix that.
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 64}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 256, "BLOCK_N": 32, "BLOCK_K": 64}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 256, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 128}, num_warps=4, num_stages=4),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr, bias_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # ---- which C tile is mine? ----
    # Instead of plain row-major tile order, walk tiles in "groups" of GROUP_M
    # rows. Tiles that run close together in time then share rows of A /
    # columns of B, which are still hot in L2 cache. Free ~10-20% on big shapes.
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # ---- pointers to my first A and B tiles ----
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + rm[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = b_ptr + rk[:, None] * stride_bk + rn[None, :] * stride_bn

    # ---- march down K, accumulating in fp32 registers ----
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=rk[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=rk[:, None] < K - k * BLOCK_K, other=0.0)
        acc = tl.dot(a, b, acc)  # tl.dot = "use the tensor cores"
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # ---- epilogue: fuse the bias add here ----
    # As a separate op, `y = y + b` costs a full read AND write of the output
    # tensor through VRAM. Done here, the accumulator is already in registers
    # and the bias is one tiny broadcast load. Free.
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]

    c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=mask)


@triton.jit
def matmul_split_k_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """SPLIT-K matmul, for tall-skinny reductions like dW = dy^T @ x.

    The normal kernel gives one program per output tile. That is fine when
    the output is big. But a weight gradient has a HUGE K (every token in the
    batch) and a TINY output: (384 x 16384) @ (16384 x 384) is 36 tiles on a
    188-SM GPU — 80% of the chip idle, exactly the LayerNorm bug again.

    Fix: give each output tile SPLIT_K programs, each walking a stride-SPLIT_K
    slice of the K loop, and atomically accumulate. Occupancy goes up by
    SPLIT_K; the cost is one fp32 atomic per tile per program.
    """
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + rm[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = b_ptr + rk[:, None] * stride_bk + rn[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(pid_k * BLOCK_K, K, SPLIT_K * BLOCK_K):
        k_mask = (k + tl.arange(0, BLOCK_K)) < K
        a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += SPLIT_K * BLOCK_K * stride_ak
        b_ptrs += SPLIT_K * BLOCK_K * stride_bk

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    tl.atomic_add(c_ptrs, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


def matmul_split_k(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """C = A @ B in fp32, parallelized over K. For small-output, large-K shapes."""
    M, K = a.shape
    K2, N = b.shape
    assert K == K2
    BLOCK_M = BLOCK_N = 64
    BLOCK_K = 64

    n_tiles = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    # aim for ~2 waves over 188 SMs, capped by how many K-steps exist
    split_k = max(1, min(32, 376 // max(n_tiles, 1), triton.cdiv(K, BLOCK_K)))

    c = torch.zeros((M, N), device=a.device, dtype=torch.float32)  # atomics accumulate
    matmul_split_k_kernel[(n_tiles, split_k)](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, SPLIT_K=split_k,
        num_warps=4, num_stages=3,
    )
    return c


def matmul(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor = None) -> torch.Tensor:
    """C = A @ B (+ bias), bias broadcast over rows and fused into the epilogue."""
    M, K = a.shape
    K2, N = b.shape
    assert K == K2
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    matmul_kernel[grid](
        a, b, c, bias if bias is not None else a,   # dummy ptr when unused
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        GROUP_M=8,
        HAS_BIAS=bias is not None,
    )
    return c


def main():
    torch.manual_seed(0)
    device = "cuda"

    # --- correctness ---
    # Lesson learned the hard way: cuBLAS in fp16 is NOT ground truth (by
    # default it may accumulate parts of the sum in fp16 for speed). So we
    # judge both implementations against an fp32 matmul, and require our
    # error to be no worse than cuBLAS's error on the same problem.
    for M, K, N in [(1, 1, 1), (17, 65, 33), (256, 512, 128), (1000, 771, 513), (4096, 4096, 4096)]:
        a = torch.randn((M, K), device=device, dtype=torch.float16)
        b = torch.randn((K, N), device=device, dtype=torch.float16)
        truth = a.float() @ b.float()
        err_ours = (matmul(a, b).float() - truth).abs().max().item()
        err_cublas = ((a @ b).float() - truth).abs().max().item()
        assert err_ours <= err_cublas * 2 + 1e-4, f"MISMATCH {(M, K, N)}: ours={err_ours} cublas={err_cublas}"

        # Fused bias, judged against fp32 truth — NOT against the separate
        # add, which rounds twice (matmul->fp16, then +bias->fp16). Fusing
        # keeps the accumulator in fp32 through the add, so it rounds once
        # and is strictly more accurate.
        bias = torch.randn(N, device=device, dtype=torch.float16)
        truth_b = truth + bias.float()
        err_fused = (matmul(a, b, bias).float() - truth_b).abs().max().item()
        err_sep = ((matmul(a, b) + bias).float() - truth_b).abs().max().item()
        assert err_fused <= err_sep + 1e-4, f"BIAS MISMATCH {(M, K, N)}: fused={err_fused} sep={err_sep}"

        # split-K path accumulates in fp32 across programs -> at least as good
        err_sk = (matmul_split_k(a, b) - truth).abs().max().item()
        assert err_sk <= err_cublas * 2 + 1e-4, f"SPLIT-K MISMATCH {(M, K, N)}: {err_sk}"
        print(f"[correctness] ({M:>5} x {K:>5} x {N:>5})  err vs fp32: ours={err_ours:.2e}  cublas={err_cublas:.2e}  bias ok")

    # --- benchmark: square shapes, TFLOPS ---
    print(f"\n[benchmark] C=A@B, fp16, vs cuBLAS (torch.matmul)")
    print(f"  {'shape':<20}{'triton':>12}{'cuBLAS':>12}{'ratio':>9}")
    for size in [1024, 2048, 4096, 8192]:
        a = torch.randn((size, size), device=device, dtype=torch.float16)
        b = torch.randn((size, size), device=device, dtype=torch.float16)
        flops = 2 * size**3  # each output element: K multiplies + K adds

        ms_triton = triton.testing.do_bench(lambda: matmul(a, b))
        ms_cublas = triton.testing.do_bench(lambda: a @ b)

        tf_triton = flops / (ms_triton / 1e3) / 1e12
        tf_cublas = flops / (ms_cublas / 1e3) / 1e12
        print(f"  {size:>5} x {size:<5}       {tf_triton:>8.1f} TF {tf_cublas:>9.1f} TF {tf_triton / tf_cublas:>8.0%}")


if __name__ == "__main__":
    main()
