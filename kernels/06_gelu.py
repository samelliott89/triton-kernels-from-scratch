"""
Kernel 6: GELU forward + backward (tanh approximation — the GPT-2 flavor).

    gelu(x) = 0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 * x^3) ))

Pure elementwise, so the kernel structure is vector-add with more math per
element. The only real content here:

1. STABLE TANH. Triton gives us exp; the naive tanh(z) = (e^2z - 1)/(e^2z + 1)
   overflows to inf/inf = NaN for large z. Rewrite with a NEGATIVE exponent so
   the exp can only shrink:
       tanh(|z|) = (1 - e^(-2|z|)) / (1 + e^(-2|z|)),  then restore the sign.

2. RECOMPUTE, DON'T STASH. The backward needs tanh(inner) again. We could
   save it in the forward... but that's an extra N-element round trip through
   VRAM, while recomputing it from x is a handful of register ops. Same
   trade every kernel keeps making: FLOPs are cheap, memory traffic is not.

Backward, by differentiating the formula (t = tanh(inner)):
    dgelu/dx = 0.5 * (1 + t) + 0.5 * x * (1 - t^2) * sqrt(2/pi) * (1 + 3 * 0.044715 * x^2)
"""

import torch
import triton
import triton.language as tl

# constants must be tl.constexpr to be visible inside @triton.jit functions
SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
C = tl.constexpr(0.044715)


@triton.jit
def _tanh(z):
    e = tl.exp(-2 * tl.abs(z))          # always <= 1, cannot overflow
    t = (1 - e) / (1 + e)
    return tl.where(z >= 0, t, -t)


@triton.jit
def gelu_fwd_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)

    t = _tanh(SQRT_2_OVER_PI * (x + C * x * x * x))
    y = 0.5 * x * (1 + t)

    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def gelu_bwd_kernel(x_ptr, dy_ptr, dx_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask).to(tl.float32)

    t = _tanh(SQRT_2_OVER_PI * (x + C * x * x * x))   # recomputed, not stashed
    dinner = SQRT_2_OVER_PI * (1 + 3 * C * x * x)
    dgelu = 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * dinner

    tl.store(dx_ptr + offs, (dy * dgelu).to(dx_ptr.dtype.element_ty), mask=mask)


class GELU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        grid = (triton.cdiv(n, 1024),)
        gelu_fwd_kernel[grid](x, y, n, BLOCK=1024)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        n = x.numel()
        grid = (triton.cdiv(n, 1024),)
        gelu_bwd_kernel[grid](x, dy.contiguous(), dx, n, BLOCK=1024)
        return dx


gelu = GELU.apply


def main():
    torch.manual_seed(0)
    device = "cuda"
    torch_gelu = lambda x: torch.nn.functional.gelu(x, approximate="tanh")

    # --- correctness (include huge values to prove the tanh is stable) ---
    for n, dtype in [(97, torch.float32), (10_000, torch.float32),
                     (1_000_003, torch.float16), (1 << 24, torch.float16)]:
        x0 = torch.randn(n, device=device, dtype=dtype) * 10   # some |x| > 30
        dy = torch.randn(n, device=device, dtype=dtype)

        def run(fn, dt):
            x = x0.detach().clone().to(dt).requires_grad_()
            fn(x).backward(dy.to(dt))
            return x.grad

        g_ours, g_torch = run(gelu, dtype), run(torch_gelu, dtype)
        g_truth = run(torch_gelu, torch.float32)

        y_err = (gelu(x0).float() - torch_gelu(x0.float())).abs().max().item()
        g_err = (g_ours.float() - g_truth).abs().max().item()
        g_err_t = (g_torch.float() - g_truth).abs().max().item()
        assert not gelu(x0).isnan().any() and not g_ours.isnan().any()
        assert y_err <= 1e-2 and g_err <= g_err_t * 2 + 1e-2, \
            f"MISMATCH n={n}: y_err={y_err} g={g_err} torch={g_err_t}"
        print(f"[correctness] n={n:>10,} {str(dtype):<14} y_err={y_err:.2e}  dx_err={g_err:.2e} (torch {g_err_t:.2e})  ok")

    # --- benchmark: GPT-2 MLP activation shape ---
    print("\n[benchmark] GELU fwd+bwd, fp16")
    print(f"  {'shape':<18}{'ours':>12}{'torch':>12}")
    for M, N in [(8192, 3072), (16384, 6400)]:
        x = torch.randn((M, N), device=device, dtype=torch.float16, requires_grad=True)
        dy = torch.randn((M, N), device=device, dtype=torch.float16)
        ms_ours = triton.testing.do_bench(lambda: gelu(x).backward(dy))
        ms_torch = triton.testing.do_bench(lambda: torch_gelu(x).backward(dy))
        print(f"  {M:>6} x {N:<6}  {ms_ours:>9.3f} ms{ms_torch:>9.3f} ms")


if __name__ == "__main__":
    main()
