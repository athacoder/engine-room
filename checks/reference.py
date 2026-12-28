"""The answer keys. Runs the same weights on the processor, one layer at a time, and saves the numbers between
layers. None of our code is used.

  exact  my own few lines in 64-bit: as good as the true answer
  full   Hugging Face's own Qwen3 layers in 32-bit
  half   the same, with keys and values rounded to 16 bits, as an engine's cache does

Nobody's 32-bit run equals the true answer. How far Hugging Face's is from it says how far ours may be.
"""
import json, pathlib, sys, time
import numpy as np, torch
from gguf import GGUFReader
from gguf.quants import dequantize
from tokenizers import Tokenizer
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding

path, name = sys.argv[1], sys.argv[2]
TEXTS = {
    "english": "<|im_start|>user\nWhy do trains run late? Explain in simple words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nTrains run late because of many small problems that",
    "hindi": "<|im_start|>user\nरेलगाड़ी समय पर क्यों नहीं चलती?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nरेलगाड़ी के देर से चलने के कई कारण",
}
reader = GGUFReader(path)
T = {t.name: t for t in reader.tensors}
fact = lambda k: reader.fields[k].contents()
load = lambda n: torch.from_numpy(np.ascontiguousarray(dequantize(T[n].data, T[n].tensor_type)).astype(np.float32))
cfg = Qwen3Config(
    vocab_size=int(T["token_embd.weight"].shape[1]), hidden_size=fact("qwen3.embedding_length"), intermediate_size=fact("qwen3.feed_forward_length"),
    num_hidden_layers=fact("qwen3.block_count"), num_attention_heads=fact("qwen3.attention.head_count"), num_key_value_heads=fact("qwen3.attention.head_count_kv"),
    head_dim=fact("qwen3.attention.key_length"), rms_norm_eps=fact("qwen3.attention.layer_norm_rms_epsilon"),
    rope_parameters={"rope_type": "default", "rope_theta": fact("qwen3.rope.freq_base")},
)
cfg._attn_implementation = "eager"

class HalfCache:
    def update(self, k, v, *a, **kw):
        return k.half().float(), v.half().float()

cache = pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots"
hf = Tokenizer.from_file(str(next(cache.glob("*/tokenizer.json"))))
embed = load("token_embd.weight")
runs = []
for lang, text in TEXTS.items():
    ids = hf.encode(text, add_special_tokens=False).ids
    for kind in ("half", "full", "exact"):
        x = embed[ids][None]
        runs.append(dict(lang=lang, kind=kind, ids=ids, x=x.double() if kind == "exact" else x, states=[]))
rope = Qwen3RotaryEmbedding(cfg)

def exact_layer(x, w):
    """One layer in 64-bit, written out."""
    unit = lambda v, by: v / (v.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps).sqrt() * by
    n, hd, kv = x.shape[0], cfg.head_dim, cfg.num_key_value_heads
    angle = torch.arange(n).double()[:, None] / cfg.rope_parameters["rope_theta"] ** (torch.arange(0, hd, 2).double() / hd)
    def turn(v):
        a, b = v[..., : hd // 2], v[..., hd // 2 :]
        c, s = angle.cos()[:, None], angle.sin()[:, None]
        return torch.cat([a * c - b * s, b * c + a * s], -1)
    y = unit(x, w["input_layernorm"])
    q = turn(unit((y @ w["self_attn.q_proj"].T).view(n, -1, hd), w["self_attn.q_norm"]))
    k = turn(unit((y @ w["self_attn.k_proj"].T).view(n, kv, hd), w["self_attn.k_norm"]))
    v = (y @ w["self_attn.v_proj"].T).view(n, kv, hd)
    of = torch.arange(q.shape[1]) // (q.shape[1] // kv)
    s = torch.einsum("ahd,bhd->hab", q, k[:, of]) / hd**0.5
    s = s.masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), float("-inf")).softmax(-1)
    x = x + torch.einsum("hab,bhd->ahd", s, v[:, of]).reshape(n, -1) @ w["self_attn.o_proj"].T
    y = unit(x, w["post_attention_layernorm"])
    g = y @ w["mlp.gate_proj"].T
    return x + (g * g.sigmoid() * (y @ w["mlp.up_proj"].T)) @ w["mlp.down_proj"].T

NAMES = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
         "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down", "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm"}
t0 = time.time()
with torch.no_grad():
    for i in range(cfg.num_hidden_layers):
        layer = Qwen3DecoderLayer(cfg, i)
        weights = {a: load(f"blk.{i}.{b}.weight") for a, b in NAMES.items()}
        layer.load_state_dict({f"{a}.weight": w for a, w in weights.items()})
        wide = {a: w.double() for a, w in weights.items()}
        layer.eval()
        for r in runs:
            n = len(r["ids"])
            r["states"].append(r["x"][0].numpy().copy())
            if r["kind"] == "exact":
                r["x"] = exact_layer(r["x"][0], wide)[None]
                continue
            mask = torch.full((n, n), float("-inf")).triu(1)[None, None]
            pos = torch.arange(n)[None]
            out = layer(r["x"], attention_mask=mask, position_ids=pos, cache=HalfCache() if r["kind"] == "half" else None, position_embeddings=rope(r["x"], pos))
            r["x"] = out[0] if isinstance(out, tuple) else out
    head = load("output.weight") if "output.weight" in T else embed
    w = load("output_norm.weight")
    folder = pathlib.Path("reference"); folder.mkdir(exist_ok=True)
    for r in runs:
        x = r["x"][0]
        r["states"].append(x.numpy().copy())
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * w
        # in slices: the whole table in 64-bit would need 3 GB
        scores = torch.cat([y @ part.to(y.dtype).T for part in head.split(8192)], -1)
        stem = folder / f"{name}-{r['lang']}-{r['kind']}"
        np.concatenate([np.stack(r["states"]).reshape(-1), scores.numpy().reshape(-1)]).astype("<f4").tofile(f"{stem}.bin")
        pathlib.Path(f"{stem}.json").write_text(json.dumps(dict(ids=r["ids"], layers=cfg.num_hidden_layers, dim=cfg.hidden_size, vocab=cfg.vocab_size)))
        print(stem, len(r["ids"]), "tokens, next:", repr(hf.decode([int(scores[-1].argmax())])))
print(round(time.time() - t0), "s")
