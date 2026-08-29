"""
Kernel 11: per-component profile — where does our 1.6 ms/step deficit live?

10_train_gpt2.py runs 14.0 ms/step against eager PyTorch's 12.4. That number
is a sum. This script decomposes it: time every component at the EXACT shapes
the model uses, forward+backward, ours vs torch, then multiply by how often
each runs per step. The components that lose get fixed; the rest are noise.

Read the OURS-TORCH column. Positive means we lose that many ms per step.
"""

import importlib.util
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

HERE = Path(__file__).parent


def _load(fname):
    spec = importlib.util.spec_from_file_location("k" + fname[:3].strip("_"), HERE / f"{fname}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


train = _load("10_train_gpt2")
HALF = train.HALF
TritonLinear = train.TritonLinear
flash_attention = train.flash_attention
layernorm_k = _load("05_layernorm").layernorm
gelu = _load("06_gelu").gelu
cross_entropy = _load("07_cross_entropy").cross_entropy
embedding = _load("08_embedding").embedding
TritonAdamW = _load("09_adamw").TritonAdamW

# model geometry from 10_train_gpt2.py
B, T, C, H, LAYERS, VOCAB = 64, 256, 384, 6, 6, 65
M = B * T
D = C // H
dev = "cuda"


def bench_pair(name, count, ours_fn, torch_fn):
    ms_o = triton.testing.do_bench(ours_fn)
    ms_t = triton.testing.do_bench(torch_fn)
    return name, count, ms_o * count, ms_t * count


def linear_case(name, count, in_f, out_f, rows=M):
    x = torch.randn((rows, in_f), device=dev, requires_grad=True)
    W = torch.randn((out_f, in_f), device=dev) * 0.02
    W.requires_grad_()
    b = torch.zeros(out_f, device=dev, requires_grad=True)
    dy = torch.randn((rows, out_f), device=dev, dtype=HALF)

    def ours():
        TritonLinear.apply(x, W, b).backward(dy)

    def torch_impl():
        F.linear(x.to(HALF), W.to(HALF), b.to(HALF)).backward(dy)

    return bench_pair(name, count, ours, torch_impl)


def main():
    torch.manual_seed(0)
    rows = []

    # ---- linears (fwd+bwd) ----
    rows.append(linear_case("linear qkv   (384->1152)", LAYERS, C, 3 * C))
    rows.append(linear_case("linear proj  (384->384)", LAYERS, C, C))
    rows.append(linear_case("linear fc    (384->1536)", LAYERS, C, 4 * C))
    rows.append(linear_case("linear fc2   (1536->384)", LAYERS, 4 * C, C))
    rows.append(linear_case("lm head      (384->65)", 1, C, VOCAB))

    # ---- attention ----
    qkv = [torch.randn((B, H, T, D), device=dev, dtype=HALF, requires_grad=True) for _ in range(3)]
    do = torch.randn((B, H, T, D), device=dev, dtype=HALF)
    rows.append(bench_pair(
        "attention (B64 H6 T256 D64)", LAYERS,
        lambda: flash_attention(*qkv).backward(do),
        lambda: F.scaled_dot_product_attention(*qkv, is_causal=True).backward(do),
    ))

    # ---- layernorm ----
    x = torch.randn((B, T, C), device=dev, requires_grad=True)
    w = torch.ones(C, device=dev, requires_grad=True)
    bb = torch.zeros(C, device=dev, requires_grad=True)
    dy = torch.randn((B, T, C), device=dev)
    rows.append(bench_pair(
        "layernorm (16384 x 384)", 2 * LAYERS + 1,
        lambda: layernorm_k(x, w, bb, 1e-5).backward(dy),
        lambda: F.layer_norm(x, (C,), w, bb, 1e-5).backward(dy),
    ))

    # ---- gelu ----
    xg = torch.randn((M, 4 * C), device=dev, dtype=HALF, requires_grad=True)
    dg = torch.randn((M, 4 * C), device=dev, dtype=HALF)
    rows.append(bench_pair(
        "gelu (16384 x 1536)", LAYERS,
        lambda: gelu(xg).backward(dg),
        lambda: F.gelu(xg, approximate="tanh").backward(dg),
    ))

    # ---- cross entropy ----
    lg = torch.randn((M, VOCAB), device=dev, dtype=HALF, requires_grad=True)
    tgt = torch.randint(VOCAB, (M,), device=dev)
    rows.append(bench_pair(
        "cross entropy (16384 x 65)", 1,
        lambda: cross_entropy(lg, tgt).mean().backward(),
        lambda: F.cross_entropy(lg, tgt, reduction="none").mean().backward(),
    ))

    # ---- embedding ----
    idx = torch.randint(VOCAB, (M,), device=dev)
    tbl = torch.randn((VOCAB, C), device=dev, requires_grad=True)
    de = torch.randn((M, C), device=dev)
    rows.append(bench_pair(
        "embedding wte (16384 tok)", 1,
        lambda: embedding(idx, tbl).backward(de),
        lambda: F.embedding(idx, tbl).backward(de),
    ))

    # ---- optimizer (real parameter set) ----
    cfg = train.Config()
    cfg.vocab = VOCAB
    model = train.GPT(cfg, train.TorchOps).cuda()
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt_o = TritonAdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.99), weight_decay=0.1)
    opt_t = train._torch_adamw(model.parameters(), 1e-3, 0.1)
    rows.append(bench_pair("adamw step (10.8M params)", 1, opt_o.step, opt_t.step))

    # ---- report ----
    print(f"\n  {'component':<30}{'n':>4}{'ours':>10}{'torch':>10}{'delta':>10}")
    print("  " + "-" * 64)
    tot_o = tot_t = 0.0
    for name, count, ms_o, ms_t in sorted(rows, key=lambda r: r[2] - r[3], reverse=True):
        tot_o += ms_o
        tot_t += ms_t
        print(f"  {name:<30}{count:>4}{ms_o:>9.3f}{ms_t:>10.3f}{ms_o - ms_t:>+10.3f}")
    print("  " + "-" * 64)
    print(f"  {'SUM OF KERNELS':<30}{'':>4}{tot_o:>9.3f}{tot_t:>10.3f}{tot_o - tot_t:>+10.3f}")
    print(f"\n  measured step time was 13.5 ms (ours) vs 12.9 ms (torch)")
    print(f"  unexplained overhead: {13.5 - tot_o:.2f} ms ours, {12.9 - tot_t:.2f} ms torch")
    print("  (positive = python, casts, reshapes, residual adds, clip_grad_norm")
    print("   negative = isolated per-component benches overestimate in-step cost)")


if __name__ == "__main__":
    main()
