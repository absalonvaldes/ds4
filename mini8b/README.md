# mini8b

A minimal, readable inference engine for **Llama-architecture** models, written
in plain C as a **learning platform**. The entire forward pass is in one file
(`engine.c`), fp32, no SIMD, no quantization — correctness first, then improve
incrementally.

This is *not* trying to beat `llama.cpp`. It exists to understand transformer
inference from the bottom up, and to be a base you can sharpen step by step.

## What it does today (Milestone 0)

- Loads a Llama-arch model (Llama 3.x / Qwen2-style: RMSNorm, RoPE, SwiGLU, GQA).
- Full fp32 forward pass with a KV cache.
- Byte-level BPE tokenizer.
- Greedy / temperature / top-p sampling.
- Weights are `mmap`'d (no full copy into heap).

> **fp32 caveat:** an 8B model in fp32 is ~32GB and will not fit in 8GB of RAM.
> Validate correctness first with a **small** model (e.g. `Llama-3.2-1B`).
> Running a real 8B inside 8GB is the **int4 milestone** below — the codebase is
> structured for it, but it is not implemented yet.

## Build & run

```sh
make                              # builds ./engine
pip install torch transformers
python export.py --model meta-llama/Llama-3.2-1B --out-dir .
./engine -m model.bin -z tokenizer.bin -p "Once upon a time" -n 200 -t 0.8
```

Flags: `-m` model, `-z` tokenizer, `-p` prompt, `-n` steps, `-t` temperature,
`-P` top-p, `-s` seed.

## Files

| File | Role |
|------|------|
| `engine.c`   | Config, weight mmap, forward pass, sampling, BPE tokenizer, REPL |
| `export.py`  | HF model → `model.bin` + `tokenizer.bin` (fp32 baseline) |
| `Makefile`   | `make` (portable) / `make fast` (`-march=native -ffast-math`) |

## Incremental roadmap

The point of this project is the climb. Each step is small and measurable.

1. **Correctness harness.** Dump logits for a fixed prompt and diff against HF
   (`transformers`) for the same model. This is your regression net — build it
   before optimizing anything. *(Mirror of how `ds4` validates against official
   logits.)*
2. **int8 weights.** Quantize linear weights to int8 with per-row scales; add an
   int8×fp32 `matmul`. ~2× less memory bandwidth → first real speedup. Lets a 3B
   fit comfortably.
3. **int4 weights (the 8GB goal).** Q4 block quantization (groups of 32/64 with
   a scale). This is what makes an 8B fit in ~4.5GB and run on an 8GB machine.
4. **SIMD matmul.** AVX2 (x86) and NEON (ARM) dot-product kernels with runtime
   CPU dispatch. The single biggest speed lever after quantization.
5. **Threading.** Parallelize `matmul` rows with a simple thread pool.
6. **KV cache quantization.** int8 KV to cut memory for long contexts.
7. **imatrix-weighted quantization.** Weight quant error by activation
   importance — the biggest *quality* lever at low bit-width.
8. **Proper tokenizer.** Add the regex pre-tokenizer so encodings match HF
   exactly (v0 omits it — see limitation below).

## Known limitations (v0)

- No regex pre-tokenization, so BPE splits can differ slightly from HF. Fine for
  learning; fix in roadmap step 8.
- fp32 only; large models won't fit until int4 lands.
- Scalar math, single-threaded: slow on purpose, clear on purpose.
- Tested for Llama 3.x / Qwen2-style only. Models with attention biases or QK-norm
  (e.g. some Qwen variants) need small additions.
