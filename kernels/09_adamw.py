"""
Kernel 9: fused AdamW step.

The AdamW update, per parameter element:
    m = b1*m + (1-b1)*g                     # momentum (EMA of gradients)
    v = b2*v + (1-b2)*g^2                   # EMA of squared gradients
    m_hat = m / (1 - b1^t)                  # bias correction (t = step)
    v_hat = v / (1 - b2^t)
    p = p - lr * ( m_hat / (sqrt(v_hat) + eps) + wd * p )   # decoupled decay

That's ~10 arithmetic ops — but written as separate PyTorch tensor ops, each
line is its own kernel making a full round trip over the parameters through
VRAM. For a model with P parameters, one optimizer step moves ~10x P floats
of pointless traffic.

Fused: ONE kernel per tensor. Load p, g, m, v once (4 reads), do all the math
in registers, store p, m, v (3 writes). The optimizer step becomes exactly as
expensive as its irreducible memory traffic. This is the same "demote
intermediates from DRAM tensors to registers" story as kernel 02 — applied
to the optimizer instead of the model.

Multi-tensor: ONE launch for ALL tensors.

One kernel per tensor is still slow for a real model: GPT-2 has ~73
parameters, so a step fires ~73 small kernel launches. Each launch costs
several microseconds of driver + Python time, and the small tensors (384
vectors) run as single-program kernels that take up almost no time on the
GPU. The launches, not the math, are the cost.

The fix: pass the kernel an ARRAY OF POINTERS (one per tensor) plus per
tensor size and weight decay. Each program finds which tensor it belongs to
(by counting how many chunk boundaries are below its program id), casts the
loaded int64 address to a real pointer, and updates that tensor's chunk.
73 launches become 1. This is the same structure as PyTorch's
_fused_adamw — except the pointer table here is a device tensor.

Only the GRAD pointers change between steps: autograd allocates a fresh grad
tensor each backward, so the grad pointer table is rebuilt per step (73
data_ptr() calls in Python — small but real; p/m/v tables are built once).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def adamw_kernel(
    p_ptr, g_ptr, m_ptr, v_ptr,
    n, lr, beta1, beta2, eps, wd, bc1, bc2,   # bc = 1 - beta^t, precomputed
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n

    p = tl.load(p_ptr + offs, mask=mask).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask)
    v = tl.load(v_ptr + offs, mask=mask)

    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    m_hat = m / bc1
    v_hat = v / bc2
    p = p - lr * (m_hat / (tl.sqrt(v_hat) + eps) + wd * p)

    tl.store(p_ptr + offs, p.to(p_ptr.dtype.element_ty), mask=mask)
    tl.store(m_ptr + offs, m, mask=mask)
    tl.store(v_ptr + offs, v, mask=mask)


@triton.jit
def adamw_mt_kernel(
    p_ptrs, g_ptrs, m_ptrs, v_ptrs,    # int64 device arrays: data_ptr per tensor
    chunk_cum, sizes, wds,             # per tensor: first chunk id, numel, decay
    n_tensors,
    lr, beta1, beta2, eps, bc1, bc2,
    BLOCK: tl.constexpr, NBLK: tl.constexpr,   # NBLK = power of 2 >= n_tensors
):
    pid = tl.program_id(0)

    # Which tensor owns this chunk? chunk_cum[i] = first chunk id of tensor i,
    # so tensor i owns chunks [cum[i], cum[i+1]). idx = (count of cum <= pid) - 1.
    ar = tl.arange(0, NBLK)
    am = ar < n_tensors
    cum = tl.load(chunk_cum + ar, mask=am, other=2**30)
    idx = tl.sum((cum <= pid).to(tl.int32), axis=0) - 1
    prev = tl.max(tl.where(cum <= pid, cum, 0), axis=0)   # first chunk of tensor idx

    p_ptr = tl.load(p_ptrs + idx).to(tl.pointer_type(tl.float32))
    g_ptr = tl.load(g_ptrs + idx).to(tl.pointer_type(tl.float32))
    m_ptr = tl.load(m_ptrs + idx).to(tl.pointer_type(tl.float32))
    v_ptr = tl.load(v_ptrs + idx).to(tl.pointer_type(tl.float32))
    n = tl.load(sizes + idx)
    wd = tl.load(wds + idx)

    # All tensors are fp32, so one kernel serves every tensor.
    local = (pid - prev) * BLOCK + tl.arange(0, BLOCK)
    mask = local < n
    p = tl.load(p_ptr + local, mask=mask)
    g = tl.load(g_ptr + local, mask=mask)
    m = tl.load(m_ptr + local, mask=mask)
    v = tl.load(v_ptr + local, mask=mask)

    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    m_hat = m / bc1
    v_hat = v / bc2
    p = p - lr * (m_hat / (tl.sqrt(v_hat) + eps) + wd * p)

    tl.store(p_ptr + local, p, mask=mask)
    tl.store(m_ptr + local, m, mask=mask)
    tl.store(v_ptr + local, v, mask=mask)


class TritonAdamW:
    """AdamW on fused Triton kernels. fp32 params + fp32 optimizer state.

    multi_tensor=True (default): one launch over all params via a device
    pointer table. multi_tensor=False: one launch per param (the baseline
    kept for the before/after benchmark in main()).
    """

    def __init__(self, params, lr=3e-4, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.01, multi_tensor=True):
        self.params = [p for p in params if p.requires_grad]
        self.lr, (self.b1, self.b2) = lr, betas
        self.eps, self.wd = eps, weight_decay
        self.t = 0
        self.state = {p: (torch.zeros_like(p, dtype=torch.float32),
                          torch.zeros_like(p, dtype=torch.float32)) for p in self.params}
        assert all(p.dtype == torch.float32 and p.is_contiguous() for p in self.params)

        self.multi = multi_tensor
        if not multi_tensor:
            return
        self.BLOCK = 1024
        N = len(self.params)
        NBLK = triton.next_power_of_2(max(N, 2))
        dev = self.params[0].device
        # static tables: params and optimizer state never move
        p_ptrs = [p.data_ptr() for p in self.params]
        m_ptrs = [self.state[p][0].data_ptr() for p in self.params]
        v_ptrs = [self.state[p][1].data_ptr() for p in self.params]
        sizes = [p.numel() for p in self.params]
        cum, c = [], 0
        for p in self.params:
            cum.append(c)
            c += triton.cdiv(p.numel(), self.BLOCK)
        self.grid = (c,)
        self.N, self.NBLK = N, NBLK
        self.p_ptrs = torch.tensor(p_ptrs, dtype=torch.int64, device=dev)
        self.m_ptrs = torch.tensor(m_ptrs, dtype=torch.int64, device=dev)
        self.v_ptrs = torch.tensor(v_ptrs, dtype=torch.int64, device=dev)
        self.chunk_cum = torch.tensor(cum, dtype=torch.int32, device=dev)
        self.sizes = torch.tensor(sizes, dtype=torch.int32, device=dev)
        # standard practice: decay only matrices; layernorm gains, biases and
        # other 1D params stay alone
        self.wds = torch.tensor([self.wd if p.ndim >= 2 else 0.0 for p in self.params],
                                dtype=torch.float32, device=dev)
        self.g_ptrs = torch.empty(N, dtype=torch.int64, device=dev)

    @torch.no_grad()
    def step(self):
        self.t += 1
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t
        if not self.multi:
            self._step_loop(bc1, bc2)
            return
        if any(p.grad is None for p in self.params):
            # rare path (tied params before first use): per-tensor fallback
            self._step_loop(bc1, bc2)
            return
        # autograd hands out fresh grad tensors each step, so only the grad
        # pointer table is per-step.
        # ponytail: ~60-100 us of Python to gather 73 pointers; a flat param
        # + grad arena (Megatron-style) removes it if this ever resurfaces.
        self.g_ptrs.copy_(
            torch.tensor([p.grad.data_ptr() for p in self.params],
                         dtype=torch.int64, pin_memory=True),
            non_blocking=True,
        )
        adamw_mt_kernel[self.grid](
            self.p_ptrs, self.g_ptrs, self.m_ptrs, self.v_ptrs,
            self.chunk_cum, self.sizes, self.wds,
            self.N, self.lr, self.b1, self.b2, self.eps, bc1, bc2,
            BLOCK=self.BLOCK, NBLK=self.NBLK,
        )

    def _step_loop(self, bc1, bc2):
        BLOCK = 1024
        for p in self.params:
            if p.grad is None:
                continue
            m, v = self.state[p]
            n = p.numel()
            assert p.grad.is_contiguous()
            wd = self.wd if p.ndim >= 2 else 0.0
            adamw_kernel[(triton.cdiv(n, BLOCK),)](
                p.reshape(-1), p.grad.reshape(-1), m.reshape(-1), v.reshape(-1),
                n, self.lr, self.b1, self.b2, self.eps, wd, bc1, bc2,
                BLOCK=BLOCK,
            )

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    def state_dict(self):
        return {"t": self.t,
                "m": [m for m, _ in self.state.values()],
                "v": [v for _, v in self.state.values()]}

    def load_state_dict(self, d):
        assert len(d["m"]) == len(self.params), "param count changed"
        self.t = d["t"]
        # copy_ into the existing state tensors: the multi-tensor pointer
        # table was built from them and must not be invalidated
        for p, m, v in zip(self.params, d["m"], d["v"]):
            self.state[p][0].copy_(m)
            self.state[p][1].copy_(v)


def main():
    torch.manual_seed(0)
    device = "cuda"

    # --- correctness: march both optimizers 10 steps, params must track ---
    shapes = [(50257, 768), (768,), (768, 3072), (127,)]
    for label, multi in [("multi-tensor", True), ("per-tensor fallback", False)]:
        ours_p = [torch.randn(s, device=device).requires_grad_() for s in shapes]
        ref_p = [p.detach().clone().requires_grad_() for p in ours_p]

        opt_ours = TritonAdamW(ours_p, lr=1e-3, weight_decay=0.1, multi_tensor=multi)
        opt_ref = torch.optim.AdamW(   # mirror our decay-matrices-only policy
            [{"params": [p for p in ref_p if p.ndim >= 2], "weight_decay": 0.1},
             {"params": [p for p in ref_p if p.ndim < 2], "weight_decay": 0.0}],
            lr=1e-3)

        for step in range(10):
            grads = [torch.randn(s, device=device) for s in shapes]
            for p, r, g in zip(ours_p, ref_p, grads):
                p.grad, r.grad = g.clone(), g.clone()
            opt_ours.step()
            opt_ref.step()

        for p, r, s in zip(ours_p, ref_p, shapes):
            err = (p - r).abs().max().item()
            # torch orders the same algebra differently (mul_ then addcdiv_), so
            # fp32 rounding drifts ~4e-7/step between the two — not a logic bug
            assert err < 1e-5, f"MISMATCH {label} {s}: {err}"
            print(f"[correctness] {label:<20} {str(list(s)):<16} max param diff after 10 steps: {err:.2e}  ok")

    # --- fallback path: one grad is None, only the rest update ---
    pa = torch.randn((64,), device=device).requires_grad_()
    pb = torch.randn((32, 32), device=device).requires_grad_()
    ra = pa.detach().clone().requires_grad_()
    rb = pb.detach().clone().requires_grad_()
    oa = TritonAdamW([pa, pb], lr=1e-3, weight_decay=0.1)
    or_ = torch.optim.AdamW([{"params": [rb], "weight_decay": 0.1},
                             {"params": [ra], "weight_decay": 0.0}], lr=1e-3)
    g = torch.randn_like(pb)
    pb.grad, rb.grad = g.clone(), g.clone()   # pa/ra keep grad=None
    oa.step()
    or_.step()
    err_a, err_b = (pa - ra).abs().max().item(), (pb - rb).abs().max().item()
    assert err_a == 0.0 and err_b < 1e-5, f"None-grad fallback broken: {err_a} {err_b}"
    print(f"[correctness] {'none-grad fallback':<20} untouched={err_a:.0e} updated={err_b:.2e}  ok")

    # --- benchmark: AdamW step, fp32 params ---
    print("\n[benchmark] AdamW step, fp32 params")
    # our GPT-2 (vocab 65, dim 384, 6 layers): 73 tensors, most of them small
    # — the launch-overhead regime. Then a GPT-2-small-sized set where the
    # step is memory-bound and launch cost hides behind the kernels.
    block = [(384,), (384,), (1152, 384), (1152,), (384, 1152), (384,),
             (384,), (384,), (1152, 384), (1152,), (384, 1152), (384,)]
    small = [(65, 384)] + block * 6
    gpt2_sizes = [(50257, 768), (1024, 768)] + [(768, 2304), (768, 768), (768, 3072), (3072, 768)] * 12
    cases = [
        ("10.7M params (our GPT-2 layout)",
         [torch.randn(s, device=device).requires_grad_() for s in small]),
        ("124M params (GPT-2 small layout)",
         [torch.randn(s, device=device).requires_grad_() for s in gpt2_sizes]),
    ]
    for label, param_list in cases:
        n_total = sum(p.numel() for p in param_list)
        for p in param_list:
            p.grad = torch.randn_like(p)

        t_ours = TritonAdamW(param_list, lr=1e-3)
        t_old = TritonAdamW(param_list, lr=1e-3, multi_tensor=False)
        t_ref = torch.optim.AdamW(param_list, lr=1e-3)   # foreach (default)
        t_fused = torch.optim.AdamW(param_list, lr=1e-3, fused=True)
        t_slow = torch.optim.AdamW(param_list, lr=1e-3, foreach=False)  # eager per-op

        ms_ours = triton.testing.do_bench(t_ours.step)
        ms_old = triton.testing.do_bench(t_old.step)
        ms_ref = triton.testing.do_bench(t_ref.step)
        ms_fused = triton.testing.do_bench(t_fused.step)
        ms_slow = triton.testing.do_bench(t_slow.step)

        print(f"  {label} ({n_total/1e6:.0f}M, {len(param_list)} tensors):")
        print(f"    ours (multi-tensor)     : {ms_ours:>7.3f} ms")
        print(f"    ours (per-tensor, old)  : {ms_old:>7.3f} ms")
        print(f"    torch eager per-op      : {ms_slow:>7.3f} ms")
        print(f"    torch foreach (default) : {ms_ref:>7.3f} ms")
        print(f"    torch fused             : {ms_fused:>7.3f} ms")


if __name__ == "__main__":
    main()
