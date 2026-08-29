# gpu-kernels

Triton kernels for GPT-2 training, written from scratch and raced against eager PyTorch.

Every FLOP-heavy op in the model is a hand-written kernel: matmul, FlashAttention
(forward and backward), LayerNorm, GELU, cross-entropy, embedding, AdamW. The
capstone trains a 10.8M-param GPT-2 with them and runs an identical eager-PyTorch
model on the same weights and batches, so the loss curves have to agree.

Built on an RTX PRO 6000 Blackwell (sm_120, 188 SMs). Nothing is device-specific,
but the tile sizes and occupancy notes assume a GPU of roughly that shape.

## Result

20,000 steps on TinyStories, both lanes from identical initial weights:

| step | ours | torch | \|diff\| |
|---|---|---|---|
| 0 | 4.7913 | 4.7812 | 0.0100 |
| 10000 | 0.6549 | 0.6484 | 0.0065 |
| 19999 | 0.5922 | 0.5898 | 0.0024 |

Final val loss 0.5853 (ours) vs 0.5840 (torch). The gap *shrinks* over training —
the kernels' gradients stay correct across 20k steps, not just a short run.

Step time 13.2 ms vs 12.7 ms eager (0.96x). Summed kernel time alone is faster
than torch's; the remaining deficit is Python-side overhead — casts, reshapes,
residual adds, `clip_grad_norm`.

Sample from the trained model:

> One day, Tom found a big red box in the garden. He **was curious about the box.
> He wanted to open it right away. But as Tom opened the box, he saw a big tree.
> He thought it looked like a branch...**

## Run it

```sh
uv sync

# train: 500 steps on tiny Shakespeare, both lanes, ~1 min
uv run python kernels/10_train_gpt2.py

# a real run: 20k steps on TinyStories with checkpoints
sh data/get_tinystories.sh
uv run python kernels/10_train_gpt2.py --steps 20000 --data tinystories.txt \
    --out runs/my-run --save-every 5000

# resume after a crash (same --steps and --data)
uv run python kernels/10_train_gpt2.py --steps 20000 --data tinystories.txt \
    --resume runs/my-run

# generate from a checkpoint
uv run python kernels/10_train_gpt2.py --generate runs/my-run/ckpt_triton_020000.pt \
    --prompt "One day, Tom found a big red box in the garden. He" --tokens 400
```

Every kernel file is also runnable on its own — each one self-checks against a
PyTorch reference, then benchmarks against it:

```sh
uv run python kernels/03_matmul.py
uv run python kernels/11_profile.py   # per-component fwd+bwd, ours vs torch
```

## The kernels

| file | what it teaches |
|---|---|
| `01_vector_add.py` | program ids, offsets, masks — the shape of every kernel that follows |
| `02_fused_softmax.py` | why fusion wins: intermediates live in registers, not DRAM |
| `03_matmul.py` | tiling, `tl.dot`, autotuning, grouped tile order, split-K, fused bias epilogue |
| `04_flash_attention.py` | online softmax; attention without ever materializing the T×T matrix |
| `04b_flash_attention_bwd.py` | the backward pass — recompute P, split dK/dV and dQ to avoid atomics |
| `05_layernorm.py` | a two-pass reduction, and the row-group split that keeps 188 SMs busy |
| `06_gelu.py` | elementwise, plus numerically stable tanh |
| `07_cross_entropy.py` | online logsumexp; fused backward straight from saved statistics |
| `08_embedding.py` | gather forward, scatter-add backward via atomics |
| `09_adamw.py` | fused optimizer, then multi-tensor: one launch for all 73 parameters |
| `10_train_gpt2.py` | the capstone — full training, checkpoint/resume, generation |
| `11_profile.py` | per-component timing at real model shapes, ours vs torch |

## Three lessons that cost the most time

**Correct kernels can still waste the GPU.** Three separate kernels were right and
slow for the same reason: too few tiles to fill 188 SMs. LayerNorm's dw/db
reduction made 12 programs; the weight-gradient matmul made 36; the lm-head
gradient made 12. Grid size is a contract — nothing redistributes work you didn't
split. Correctness tests cannot see this, only a benchmark against a good
reference can. Fixes: row-group split reductions, and split-K with fp32 atomic
accumulation. LayerNorm 0.798 → 0.232 ms, lm head 0.369 → 0.140 ms, no math
changed.

**cuBLAS is not ground truth.** An fp16 matmul kernel that "fails" against
`torch.matmul` may be more accurate than the reference. Judge both against an
fp32 computation. Fusing bias into the matmul epilogue rounds once instead of
twice, so the fused path legitimately diverges from `y + b` — the assertion has
to be written against fp32 truth, not against torch.

**fp16 without loss scaling diverges.** Early-layer gradients (~1e-4) sit at
fp16's underflow floor (~6e-5). Both models' losses climbed after step ~50 until
the precision moved to bf16, which has fp32's exponent range. That's why bf16 is
the modern default.

## Known ceilings

- Generation has no KV cache: every token re-runs the full context, ~60 char/s.
- `linear fc2` is the last component still slower than torch (+0.381 ms).
- Attention assumes head_dim 64 and causal masking.

## Data

Tiny Shakespeare is vendored (1.1MB, public domain). TinyStories is downloaded by
`data/get_tinystories.sh` — a 150MB prefix of
[roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
CDLA-Sharing-1.0.
