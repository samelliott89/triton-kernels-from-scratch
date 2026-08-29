"""
Kernel 10 (capstone): a GPT-2 built ENTIRELY from our Triton kernels,
trained on a char-level text (tiny Shakespeare by default; --data
tinystories.txt for a real corpus), racing an identical eager-PyTorch
model. Supports long runs: --steps/--save-every/--out checkpoint
(model + optimizer + step; the batch schedule is regeneratable, so no
other state), and --resume <run dir>.

Every FLOP-heavy op in the model runs through kernels 03-09:
    matmul (03)         -> all linear layers, fwd AND bwd (a linear's backward
                           is just two more matmuls: dx = dy @ W, dW = dy^T @ x)
    flash attention (04/04b) -> the attention blocks
    layernorm (05), gelu (06), cross-entropy (07), embedding (08), adamw (09)
(Residual adds / bias adds / reshapes stay eager torch — they're trivially
memory-bound and identical either way.)

Precision recipe (IDENTICAL for both models, so the race is fair):
    fp32: residual stream, layernorms, master weights, optimizer state
    bf16: matmuls, attention, gelu — where the tensor cores are
Standard mixed precision, hand-rolled. bf16 rather than fp16: first attempt
used fp16 without loss scaling, and early-layer gradients (~1e-4) sat right
at fp16's underflow floor (~6e-5) — BOTH models' losses climbed after step
~50 from the gradient noise. bf16 has fp32's exponent range, so tiny
gradients survive; that's why it's the modern default.

The correctness test at system level: both models start from the SAME
weights and see the SAME batches. If our kernels' gradients are right, the
two loss curves should lie on top of each other.
"""

import argparse
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton

HERE = Path(__file__).parent
HALF = torch.bfloat16   # fp32 exponent range; see docstring


def _load(fname):
    spec = importlib.util.spec_from_file_location("k" + fname[:3], HERE / f"{fname}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_mm = _load("03_matmul")
matmul, matmul_split_k = _mm.matmul, _mm.matmul_split_k
flash_attention = _load("04b_flash_attention_bwd").flash_attention
layernorm = _load("05_layernorm").layernorm
gelu = _load("06_gelu").gelu
cross_entropy = _load("07_cross_entropy").cross_entropy
embedding = _load("08_embedding").embedding
TritonAdamW = _load("09_adamw").TritonAdamW


# ---------------------------------------------------------------- linear ----
class TritonLinear(torch.autograd.Function):
    """y = x @ W^T + b on our matmul kernel — backward is two more matmuls."""

    @staticmethod
    def forward(ctx, x, W, b):
        x16 = x.to(HALF).contiguous()
        W16 = W.to(HALF)
        y = matmul(x16, W16.t(), None if b is None else b.to(HALF))  # bias fused
        ctx.save_for_backward(x16, W16)
        ctx.x_dtype, ctx.has_bias = x.dtype, b is not None
        return y

    @staticmethod
    def backward(ctx, dy):
        x16, W16 = ctx.saved_tensors
        dy = dy.to(HALF).contiguous()
        dx = matmul(dy, W16)                    # (M, in) — big output, normal kernel
        dW = matmul_split_k(dy.t(), x16)        # (out, in) — tiny output, huge K
        db = dy.sum(0).float() if ctx.has_bias else None
        return dx.to(ctx.x_dtype), dW, db


# ------------------------------------------------- two interchangeable backends
class TritonOps:
    linear = staticmethod(lambda x, W, b: TritonLinear.apply(x, W, b))
    attention = staticmethod(flash_attention)
    layernorm = staticmethod(lambda x, w, b: layernorm(x, w, b, 1e-5))
    gelu = staticmethod(gelu)
    embedding = staticmethod(embedding)
    cross_entropy = staticmethod(cross_entropy)
    make_optimizer = staticmethod(lambda ps, lr, wd: TritonAdamW(ps, lr=lr, betas=(0.9, 0.99), weight_decay=wd))


def _torch_adamw(ps, lr, wd):
    ps = list(ps)   # decay matrices only, mirroring TritonAdamW's policy
    return torch.optim.AdamW(
        [{"params": [p for p in ps if p.ndim >= 2], "weight_decay": wd},
         {"params": [p for p in ps if p.ndim < 2], "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.99))


class TorchOps:
    linear = staticmethod(lambda x, W, b: F.linear(x.to(HALF), W.to(HALF), None if b is None else b.to(HALF)))
    attention = staticmethod(lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True))
    layernorm = staticmethod(lambda x, w, b: F.layer_norm(x, (x.shape[-1],), w, b, 1e-5))
    gelu = staticmethod(lambda x: F.gelu(x, approximate="tanh"))
    embedding = staticmethod(lambda idx, t: F.embedding(idx, t))
    cross_entropy = staticmethod(lambda lg, t: F.cross_entropy(lg, t, reduction="none"))
    make_optimizer = staticmethod(_torch_adamw)


# ------------------------------------------------------------------ model ----
class Config:
    vocab = None      # set from data
    ctx = 256         # sequence length
    dim = 384
    heads = 6         # head_dim = 64, what kernel 04 was built for
    layers = 6


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C, L = cfg.dim, cfg.layers
        std, proj_std = 0.02, 0.02 / math.sqrt(2 * L)   # GPT-2 residual init
        self.ln1_w = nn.Parameter(torch.ones(C))
        self.ln1_b = nn.Parameter(torch.zeros(C))
        self.qkv_W = nn.Parameter(torch.randn(3 * C, C) * std)
        self.qkv_b = nn.Parameter(torch.zeros(3 * C))
        self.proj_W = nn.Parameter(torch.randn(C, C) * proj_std)
        self.proj_b = nn.Parameter(torch.zeros(C))
        self.ln2_w = nn.Parameter(torch.ones(C))
        self.ln2_b = nn.Parameter(torch.zeros(C))
        self.fc_W = nn.Parameter(torch.randn(4 * C, C) * std)
        self.fc_b = nn.Parameter(torch.zeros(4 * C))
        self.fc2_W = nn.Parameter(torch.randn(C, 4 * C) * proj_std)
        self.fc2_b = nn.Parameter(torch.zeros(C))


class GPT(nn.Module):
    def __init__(self, cfg, ops):
        super().__init__()
        self.cfg, self.ops = cfg, ops
        self.wte = nn.Parameter(torch.randn(cfg.vocab, cfg.dim) * 0.02)
        self.wpe = nn.Parameter(torch.randn(cfg.ctx, cfg.dim) * 0.02)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.lnf_w = nn.Parameter(torch.ones(cfg.dim))
        self.lnf_b = nn.Parameter(torch.zeros(cfg.dim))

    def forward(self, idx):
        ops, cfg = self.ops, self.cfg
        B, T = idx.shape
        C, H = cfg.dim, cfg.heads

        pos = torch.arange(T, device=idx.device)
        x = ops.embedding(idx, self.wte) + ops.embedding(pos, self.wpe)   # fp32 residual

        for blk in self.blocks:
            # ---- attention ----
            h = ops.layernorm(x, blk.ln1_w, blk.ln1_b)
            qkv = ops.linear(h.reshape(B * T, C), blk.qkv_W, blk.qkv_b)   # fp16
            qkv = qkv.reshape(B, T, 3, H, C // H).permute(2, 0, 3, 1, 4)
            o = ops.attention(qkv[0], qkv[1], qkv[2])                     # (B,H,T,D) fp16
            o = o.permute(0, 2, 1, 3).reshape(B * T, C)
            x = x + ops.linear(o, blk.proj_W, blk.proj_b).float().reshape(B, T, C)
            # ---- mlp ----
            h = ops.layernorm(x, blk.ln2_w, blk.ln2_b)
            h = ops.linear(h.reshape(B * T, C), blk.fc_W, blk.fc_b)       # fp16
            h = ops.gelu(h)
            x = x + ops.linear(h, blk.fc2_W, blk.fc2_b).float().reshape(B, T, C)

        x = ops.layernorm(x, self.lnf_w, self.lnf_b)
        return ops.linear(x.reshape(B * T, C), self.wte, None)            # tied lm head, fp16

    def loss(self, idx, targets):
        logits = self.forward(idx)
        return self.ops.cross_entropy(logits, targets.reshape(-1)).mean()


# --------------------------------------------------------------- training ----
def load_data(fname):
    """Char-level dataset. Vectorized: a 150M-char python loop comp would
    take ~30s, the numpy gather takes under a second."""
    text = (HERE.parent / "data" / fname).read_text()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    mp = np.zeros(0x110000, dtype=np.int64)
    for c, i in stoi.items():
        mp[ord(c)] = i
    code = np.frombuffer(text.encode("utf-32-le"), dtype=np.int32)
    data = torch.from_numpy(mp[code])
    return data, itos, len(chars)


def save_ckpt(path, step, total_steps, data_name, model, opt):
    torch.save({"step": step, "steps": total_steps, "data": data_name,
                "model": model.state_dict(), "opt": opt.state_dict()}, path)


def train_run(model, opt, batch_ix, start, cfg, train_data, val_data, label,
              itos, prompt_ids, out_dir=None, save_every=0, data_name=""):
    losses, times = [], []
    for step in range(start, len(batch_ix)):
        ix = batch_ix[step]
        x = torch.stack([train_data[i:i + cfg.ctx] for i in ix]).cuda()
        y = torch.stack([train_data[i + 1:i + 1 + cfg.ctx] for i in ix]).cuda()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss = model.loss(x, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()

        times.append(time.perf_counter() - t0)
        losses.append(loss.item())
        if step % 25 == 0 or step == len(batch_ix) - 1:
            print(f"  [{label}] step {step:>4}  loss {losses[-1]:.4f}  ({times[-1]*1e3:.1f} ms)",
                  flush=True)
        if out_dir and save_every and (step + 1) % save_every == 0:
            v = val_loss(model, val_data, cfg)
            s = sample(model, prompt_ids, 300, cfg)
            text = "".join(itos[int(i)] for i in s)
            with open(out_dir / f"samples_{label}.txt", "a") as f:
                f.write(f"\n===== {label} step {step}  val {v:.4f} =====\n{text}\n")
            save_ckpt(out_dir / f"ckpt_{label}_{step + 1:06d}.pt", step + 1,
                      len(batch_ix), data_name, model, opt)
            print(f"  [{label}] step {step:>4}  val {v:.4f}  (sample + ckpt saved)", flush=True)
    warm = times[min(20, len(times)):]   # skip warmup/JIT steps
    return losses, sum(warm) / len(warm)


@torch.no_grad()
def val_loss(model, val_data, cfg, n_batches=20):
    g = torch.Generator().manual_seed(7)
    total = 0.0
    for _ in range(n_batches):
        ix = torch.randint(len(val_data) - cfg.ctx - 1, (64,), generator=g)
        x = torch.stack([val_data[i:i + cfg.ctx] for i in ix]).cuda()
        y = torch.stack([val_data[i + 1:i + 1 + cfg.ctx] for i in ix]).cuda()
        total += model.loss(x, y).item()
    return total / n_batches


@torch.no_grad()
def sample(model, prompt_ids, n_new, cfg, temp=0.8, top_k=0):
    """Autoregressive generation.

    ponytail: no KV cache — every new token re-runs the whole prompt through
    all 6 blocks, so this is O(n^2) in the sequence and ~250x more FLOPs than
    it needs. Fine for 300-char samples (~1.5s). Kernel 13 (KV-cache decode
    attention) is the fix when generation speed starts to matter.
    """
    idx = prompt_ids[None].cuda()
    # Every forward runs at the fixed shape (1, ctx). A short prompt is
    # RIGHT-padded: attention is causal, so real tokens never see the pad,
    # and position embeddings still start at 0. Varying T instead would make
    # Triton re-autotune every single token — minutes per character.
    buf = torch.zeros((1, cfg.ctx), dtype=torch.long, device="cuda")
    for _ in range(n_new):
        window = idx[:, -cfg.ctx:]
        n_real = window.shape[1]
        buf[:, :n_real] = window
        logits = model.forward(buf).reshape(1, cfg.ctx, cfg.vocab)
        logits = logits[:, n_real - 1].float() / temp
        if top_k:
            kth = logits.topk(min(top_k, cfg.vocab), dim=-1).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        nxt = torch.multinomial(torch.softmax(logits, -1), 1)
        idx = torch.cat([idx, nxt], dim=1)
    return idx[0, -n_new:]


def generate_main(args):
    """--generate: load a checkpoint, continue a prompt, print the text."""
    ck = torch.load(args.generate, weights_only=False)
    data, itos, n_chars = load_data(ck["data"])
    stoi = {c: i for i, c in itos.items()}

    cfg = Config()
    cfg.vocab = n_chars
    ops = TorchOps if args.torch_ops else TritonOps
    model = GPT(cfg, ops).cuda()
    model.load_state_dict(ck["model"])
    print(f"# {Path(args.generate).name}: step {ck['step']}/{ck['steps']} on {ck['data']}"
          f"  (vocab {n_chars}, {'torch' if args.torch_ops else 'triton'} ops)\n")

    if args.prompt is None:                    # default: prime from val split
        prompt_ids = data[int(len(data) * 0.9):][:cfg.ctx]
    else:
        unknown = sorted(set(args.prompt) - set(stoi))
        assert not unknown, f"chars not in this model's vocab: {unknown}"
        prompt_ids = torch.tensor([stoi[c] for c in args.prompt], dtype=torch.long)
    prompt_ids = prompt_ids[-cfg.ctx:]         # a longer prompt keeps its tail

    t0 = time.perf_counter()
    out = sample(model, prompt_ids, args.tokens, cfg, temp=args.temp, top_k=args.top_k)
    dt = time.perf_counter() - t0

    print("".join(itos[int(i)] for i in prompt_ids) + "\033[1m"
          + "".join(itos[int(i)] for i in out) + "\033[0m")
    print(f"\n# {args.tokens} chars in {dt:.1f}s ({args.tokens/dt:.0f} char/s, no KV cache)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--data", default="tinyshakespeare.txt")
    ap.add_argument("--out", default=None, help="dir for checkpoints/samples (off if omitted)")
    ap.add_argument("--resume", default=None, help="run dir to resume from (latest ckpt per lane)")
    ap.add_argument("--save-every", type=int, default=0, help="save+sample every N completed steps")
    ap.add_argument("--generate", default=None, help="checkpoint .pt to generate from (skips training)")
    ap.add_argument("--prompt", default=None, help="text to continue (default: val-split text)")
    ap.add_argument("--tokens", type=int, default=500, help="characters to generate")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=0, help="0 = off")
    ap.add_argument("--torch-ops", action="store_true", help="generate with eager torch instead")
    args = ap.parse_args()
    if args.generate:
        generate_main(args)
        return
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(1337)

    t0 = time.perf_counter()
    data, itos, n_chars = load_data(args.data)
    n = int(len(data) * 0.9)
    train_data, vdata = data[:n], data[n:]
    print(f"data: {args.data}  {len(data)/1e6:.1f}M chars, vocab {n_chars}  "
          f"({time.perf_counter() - t0:.1f}s)")

    cfg = Config()
    cfg.vocab = n_chars
    STEPS, BATCH = args.steps, 64

    # --- two models, identical weights, identical batches ---
    model_ours = GPT(cfg, TritonOps).cuda()
    model_torch = GPT(cfg, TorchOps).cuda()
    model_torch.load_state_dict(model_ours.state_dict())
    opt_ours = model_ours.ops.make_optimizer(model_ours.parameters(), lr=1e-3, wd=0.1)
    opt_torch = model_torch.ops.make_optimizer(model_torch.parameters(), lr=1e-3, wd=0.1)
    n_params = sum(p.numel() for p in model_ours.parameters())
    print(f"GPT-2: {cfg.layers} layers, {cfg.heads} heads, dim {cfg.dim}, "
          f"ctx {cfg.ctx}, vocab {cfg.vocab} -> {n_params/1e6:.1f}M params")
    print(f"training: {STEPS} steps, batch {BATCH} x {cfg.ctx} tokens\n")

    # batch schedule is a function of (data length, STEPS, seed) — regenerating
    # it after a crash gives the exact same batches, so no schedule to save
    g = torch.Generator().manual_seed(42)
    batch_ix = torch.randint(len(train_data) - cfg.ctx - 1, (STEPS, BATCH), generator=g)

    starts = {}
    if args.resume:
        d = Path(args.resume)
        for label, m, o in [("triton", model_ours, opt_ours),
                            ("torch", model_torch, opt_torch)]:
            cks = sorted(d.glob(f"ckpt_{label}_*.pt"))
            assert cks, f"no {label} checkpoint in {d}"
            ck = torch.load(cks[-1], weights_only=False)
            assert ck["steps"] == STEPS and ck["data"] == args.data, \
                f"resume mismatch: run was {ck['steps']} steps on {ck['data']}"
            m.load_state_dict(ck["model"])
            o.load_state_dict(ck["opt"])
            starts[label] = ck["step"]
            print(f"resuming {label} from step {ck['step']} of {STEPS}  ({cks[-1].name})")

    prompt_ids = vdata[:cfg.ctx]   # prime samples with val-split text
    kw = dict(itos=itos, prompt_ids=prompt_ids, out_dir=out_dir,
              save_every=args.save_every, data_name=args.data)

    print(f"=== ours (custom Triton kernels) ===")
    losses_ours, ms_ours = train_run(model_ours, opt_ours, batch_ix,
                                     starts.get("triton", 0), cfg,
                                     train_data, vdata, "triton", **kw)
    print("\n=== eager PyTorch ===")
    losses_torch, ms_torch = train_run(model_torch, opt_torch, batch_ix,
                                       starts.get("torch", 0), cfg,
                                       train_data, vdata, "torch", **kw)

    # --- did the loss curves match? ---
    print("\n[loss curves]  step:   ours   torch    |diff|")
    for i in sorted({0, len(losses_ours) // 2, len(losses_ours) - 1}):
        s = starts.get("triton", 0) + i
        d = abs(losses_ours[i] - losses_torch[i])
        print(f"  {s:>18}: {losses_ours[i]:>7.4f} {losses_torch[i]:>7.4f}  {d:.4f}")

    vl_ours = val_loss(model_ours, vdata, cfg)
    vl_torch = val_loss(model_torch, vdata, cfg)
    print(f"\n[val loss]   ours {vl_ours:.4f}   torch {vl_torch:.4f}")
    print(f"[step time]  ours {ms_ours*1e3:.1f} ms   torch {ms_torch*1e3:.1f} ms   "
          f"-> {ms_torch/ms_ours:.2f}x {'faster' if ms_ours < ms_torch else 'slower'}")
    tok_s = BATCH * cfg.ctx / ms_ours
    print(f"[throughput] ours: {tok_s/1e3:.0f}k tokens/sec")

    # --- the fun part ---
    out = sample(model_ours, prompt_ids, 400, cfg)
    print("\n[sample from OUR model]")
    print("".join(itos[int(i)] for i in out))


if __name__ == "__main__":
    main()
