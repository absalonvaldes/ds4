#!/usr/bin/env python3
"""Export a Llama-architecture HuggingFace model into mini8b's fp32 format.

Produces two files:
  model.bin      : 256-byte header + fp32 weights grouped by type
  tokenizer.bin  : vocab bytes + byte fallback table + BPE merges

Usage:
  pip install torch transformers
  python export.py --model meta-llama/Llama-3.2-1B --out-dir .

Start with a SMALL model (e.g. Llama-3.2-1B) to validate correctness: an 8B in
fp32 is ~32GB on disk and will not fit in 8GB of RAM. Running a real 8B in 8GB
is the int4 milestone (see README.md); this exporter is the fp32 baseline.

The weight layout and RoPE convention here MUST match engine.c:
  - tensors grouped by type, fp32, in the order map_weights() expects
  - wq/wk stored in raw HF layout (engine.c uses HF rotate_half RoPE)
"""
import argparse
import struct
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MAGIC = 0x4D4C3842  # "ML8B"
VERSION = 1


def write_model(model, cfg, path):
    sd = model.state_dict()

    def t(name):
        return sd[name].to(torch.float32).contiguous()

    n_layers = cfg.num_hidden_layers
    # lm_head tied to embeddings? (Llama 3.2 1B ties; 8B does not)
    shared = "lm_head.weight" not in sd or torch.equal(
        sd.get("lm_head.weight"), sd["model.embed_tokens.weight"]
    ) if "lm_head.weight" in sd else True

    with open(path, "wb") as f:
        # ---- 256-byte header ----
        header = struct.pack(
            "<II8if",
            MAGIC, VERSION,
            cfg.hidden_size,
            cfg.intermediate_size,
            n_layers,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.vocab_size,
            min(getattr(cfg, "max_position_embeddings", 8192), 8192),
            1 if shared else 0,
            float(getattr(cfg, "rope_theta", 500000.0)),
        )
        f.write(header)
        f.write(b"\x00" * (256 - len(header)))

        # ---- weights, grouped by type (order matches map_weights in engine.c) ----
        def w(tensor):
            f.write(tensor.numpy().tobytes())

        w(t("model.embed_tokens.weight"))
        for i in range(n_layers): w(t(f"model.layers.{i}.input_layernorm.weight"))
        for i in range(n_layers): w(t(f"model.layers.{i}.self_attn.q_proj.weight"))
        for i in range(n_layers): w(t(f"model.layers.{i}.self_attn.k_proj.weight"))
        for i in range(n_layers): w(t(f"model.layers.{i}.self_attn.v_proj.weight"))
        for i in range(n_layers): w(t(f"model.layers.{i}.self_attn.o_proj.weight"))
        for i in range(n_layers): w(t(f"model.layers.{i}.post_attention_layernorm.weight"))
        for i in range(n_layers): w(t(f"model.layers.{i}.mlp.gate_proj.weight"))
        for i in range(n_layers): w(t(f"model.layers.{i}.mlp.down_proj.weight"))
        for i in range(n_layers): w(t(f"model.layers.{i}.mlp.up_proj.weight"))
        w(t("model.norm.weight"))
        if not shared:
            w(t("lm_head.weight"))
    print(f"wrote {path} (shared_classifier={shared})")


def write_tokenizer(model_id, path):
    tok = AutoTokenizer.from_pretrained(model_id)
    fast = tok.backend_tokenizer  # tokenizers.Tokenizer
    model = fast.model  # BPE model
    vocab = tok.get_vocab()  # token string -> id
    vocab_size = max(vocab.values()) + 1

    # GPT-2 byte<->unicode map, used by byte-level BPE to make bytes printable.
    def bytes_to_unicode():
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) \
            + list(range(ord("\xae"), ord("\xff") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b); cs.append(256 + n); n += 1
        return {c: b for b, c in zip(bs, [chr(c) for c in cs])}

    u2b = bytes_to_unicode()

    def token_to_bytes(s):
        return bytes(u2b[c] for c in s)

    id_to_str = {i: s for s, i in vocab.items()}

    # raw bytes for each id
    token_bytes = []
    for i in range(vocab_size):
        s = id_to_str.get(i, "")
        try:
            token_bytes.append(token_to_bytes(s))
        except KeyError:
            token_bytes.append(s.encode("utf-8", "replace"))

    # byte fallback: the id of each single raw byte token
    inv = {chr(c): b for c, b in u2b.items()}  # unicode char -> byte
    byte_fallback = [0] * 256
    for s, i in vocab.items():
        if len(s) == 1 and s in inv:
            byte_fallback[inv[s]] = i

    # merges as (left_id, right_id, result_id) in rank order
    merges = model.get_merges() if hasattr(model, "get_merges") else None
    if merges is None:
        # fall back to reading the serialized merges list
        import json
        data = json.loads(fast.to_str())
        merges = data["model"]["merges"]
    triples = []
    for m in merges:
        a, b = m.split(" ") if isinstance(m, str) else m
        la, lb = vocab.get(a), vocab.get(b)
        res = vocab.get(a + b)
        if la is not None and lb is not None and res is not None:
            triples.append((la, lb, res))

    bos = tok.bos_token_id if tok.bos_token_id is not None else 1
    eos = tok.eos_token_id if tok.eos_token_id is not None else 2

    with open(path, "wb") as f:
        f.write(struct.pack("<4i", vocab_size, len(triples), bos, eos))
        for b in token_bytes:
            f.write(struct.pack("<i", len(b)))
            f.write(b)
        f.write(struct.pack("<256i", *byte_fallback))
        for (a, b, r) in triples:
            f.write(struct.pack("<3i", a, b, r))
    print(f"wrote {path} (vocab={vocab_size}, merges={len(triples)}, bos={bos}, eos={eos})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id or local path")
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    write_model(model, model.config, os.path.join(args.out_dir, "model.bin"))
    write_tokenizer(args.model, os.path.join(args.out_dir, "tokenizer.bin"))


if __name__ == "__main__":
    main()
