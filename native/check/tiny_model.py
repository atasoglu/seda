"""Write a small stand-in for seda-live-v1: random weights, but the real tokenizer and the layers, KV cache and
sliding window of Gemma 4 E2B, so prompts have their real length and the KV cache its real size.

    python native/check/tiny_model.py LLAMA_CPP CONFIG_JSON OUT
"""

import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

llama, config, out = map(Path, sys.argv[1:4])
sys.path.insert(0, str(llama / "gguf-py"))
import gguf

LAYERS, OWN_KV, EMBD, FF, PER_LAYER, VOCAB = 35, 15, 256, 512, 8, 262144
HEADS, WINDOW, RANK = 2, 512, 8
rng = np.random.default_rng(0)


def full(i):  # every fifth layer sees everything, the others the last WINDOW tokens
    return i % 5 == 4


def weight(rows, columns, gain=1.0):
    x = rng.standard_normal((rows, columns), np.float32) * (gain / columns**0.5)
    return x.astype(np.float16)


def norm(n, gain=1.0):
    return np.full(n, gain, np.float32)


def shapes(i):
    head = 512 if full(i) else 256
    s = {
        "attn_q": (head * HEADS, EMBD),
        "attn_output": (EMBD, head * HEADS),
        "ffn_gate": (FF, EMBD),
        "ffn_up": (FF, EMBD),
        "ffn_down": (EMBD, FF),
    }
    if i < OWN_KV:
        s |= {"attn_k": (head, EMBD), "attn_v": (head, EMBD)}
    return head, s


def language_model(path):
    w = gguf.GGUFWriter(path, "gemma4")
    w.add_block_count(LAYERS)
    w.add_context_length(131072)
    w.add_embedding_length(EMBD)
    w.add_feed_forward_length(FF)
    w.add_head_count(HEADS)
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_key_length(512)
    w.add_value_length(512)
    w.add_rope_dimension_count(512)
    w.add_rope_freq_base(1e6)
    w.add_float32("gemma4.rope.freq_base_swa", 1e4)
    w.add_uint32("gemma4.rope.dimension_count_swa", 256)
    w.add_uint32("gemma4.attention.key_length_swa", 256)
    w.add_uint32("gemma4.attention.value_length_swa", 256)
    w.add_sliding_window(WINDOW)
    w.add_uint32("gemma4.attention.shared_kv_layers", LAYERS - OWN_KV)
    w.add_uint32("gemma4.embedding_length_per_layer_input", PER_LAYER)
    w.add_array(
        "gemma4.attention.sliding_window_pattern", [not full(i) for i in range(LAYERS)]
    )
    w.add_float32("gemma4.final_logit_softcapping", 30.0)
    vocab = gguf.GGUFReader(llama / "models" / "ggml-vocab-gemma-4.gguf")
    for name, f in vocab.fields.items():
        if name.startswith("tokenizer.ggml"):
            sub = f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None
            w.add_key_value(name, f.contents(), f.types[0], sub)

    w.add_tensor("token_embd.weight", weight(VOCAB, EMBD))
    w.add_tensor("output.weight", weight(VOCAB, EMBD, 2.0))
    w.add_tensor("per_layer_token_embd.weight", weight(VOCAB, PER_LAYER * LAYERS, 4.0))
    w.add_tensor("per_layer_model_proj.weight", weight(PER_LAYER * LAYERS, EMBD))
    w.add_tensor("per_layer_proj_norm.weight", norm(PER_LAYER))
    w.add_tensor("output_norm.weight", norm(EMBD))
    freqs = np.full(256, 1e30, np.float32)
    freqs[:64] = 1.0
    w.add_tensor("rope_freqs.weight", freqs)
    for i in range(LAYERS):
        head, matrices = shapes(i)
        for name, shape in matrices.items():
            w.add_tensor(f"blk.{i}.{name}.weight", weight(*shape))
        # Small steps from layer to layer: rounding errors stay small, as in a trained model
        w.add_tensor(f"blk.{i}.attn_norm.weight", norm(EMBD))
        w.add_tensor(f"blk.{i}.ffn_norm.weight", norm(EMBD))
        w.add_tensor(f"blk.{i}.attn_q_norm.weight", norm(head, 0.2))
        for name, gain in (("attention", 0.4), ("ffw", 0.1)):
            w.add_tensor(f"blk.{i}.post_{name}_norm.weight", norm(EMBD, gain))
        w.add_tensor(f"blk.{i}.post_norm.weight", norm(EMBD, 0.1))
        if i < OWN_KV:
            w.add_tensor(f"blk.{i}.attn_k_norm.weight", norm(head))
        w.add_tensor(f"blk.{i}.inp_gate.weight", weight(PER_LAYER, EMBD))
        w.add_tensor(f"blk.{i}.proj.weight", weight(EMBD, PER_LAYER))
    finish(w)


def adapter(path):
    w = gguf.GGUFWriter(path, "gemma4")
    w.add_type("adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", float(RANK))
    for i in range(LAYERS):
        for name, (rows, columns) in shapes(i)[1].items():
            w.add_tensor(f"blk.{i}.{name}.weight.lora_a", weight(RANK, columns))
            w.add_tensor(f"blk.{i}.{name}.weight.lora_b", weight(rows, RANK))
    finish(w)


def vision(path, embd=64, heads=4, layers=2):
    w = gguf.GGUFWriter(path, "clip")
    w.add_type("mmproj")
    w.add_bool("clip.has_vision_encoder", True)
    w.add_string("clip.projector_type", "gemma4v")
    w.add_bool("clip.use_gelu", True)
    for name, x in {
        "image_size": 224,
        "patch_size": 16,
        "embedding_length": embd,
        "feed_forward_length": 2 * embd,
        "block_count": layers,
        "projection_dim": EMBD,
        "attention.head_count": heads,
    }.items():
        w.add_uint32(f"clip.vision.{name}", x)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    w.add_array("clip.vision.image_mean", [0.0] * 3)
    w.add_array("clip.vision.image_std", [1.0] * 3)
    patch = rng.standard_normal((embd, 3, 16, 16), np.float32) / 28
    w.add_tensor("v.patch_embd.weight", patch.astype(np.float16))
    table = rng.standard_normal((2, 10240, embd), np.float32) / 8
    w.add_tensor("v.position_embd.weight", table)
    for i in range(layers):
        for name in ("attn_q", "attn_k", "attn_v", "attn_out"):
            w.add_tensor(f"v.blk.{i}.{name}.weight", weight(embd, embd))
        for name in ("ffn_up", "ffn_gate"):
            w.add_tensor(f"v.blk.{i}.{name}.weight", weight(2 * embd, embd))
        w.add_tensor(f"v.blk.{i}.ffn_down.weight", weight(embd, 2 * embd))
        for name in ("ln1", "ln2", "attn_post_norm", "ffn_post_norm"):
            w.add_tensor(f"v.blk.{i}.{name}.weight", norm(embd))
        for name in ("attn_q_norm", "attn_k_norm"):
            w.add_tensor(f"v.blk.{i}.{name}.weight", norm(embd // heads))
    w.add_tensor("mm.input_projection.weight", weight(EMBD, embd))
    finish(w)


def finish(w):
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def router(folder):
    labels = ["chat", "small_task", "think"]
    a = rng.standard_normal((EMBD, 3), np.float32) / EMBD**0.5
    b = np.zeros(3, np.float32)
    head = {
        "weight": {"dtype": "F32", "shape": [EMBD, 3], "data_offsets": [0, a.nbytes]},
        "bias": {
            "dtype": "F32",
            "shape": [3],
            "data_offsets": [a.nbytes, a.nbytes + b.nbytes],
        },
    }
    raw = json.dumps(head).encode()
    data = struct.pack("<Q", len(raw)) + raw + a.tobytes() + b.tobytes()
    (folder / "router.safetensors").write_bytes(data)
    text = {"layer_input": 14, "labels": labels, "thresholds": {"chat": 2.0}}
    (folder / "router.json").write_text(json.dumps(text))


for name in ("gemma", "talker", "router"):
    (out / name).mkdir(parents=True, exist_ok=True)
shutil.copy(config, out / "config.json")
language_model(out / "gemma" / "gemma-4-e2b-it-Q4_K_M.gguf")
adapter(out / "talker" / "talker-lora-f16.gguf")
vision(out / "gemma" / "mmproj-gemma-4-e2b-it-vision-Q8_0.gguf")
router(out / "router")
