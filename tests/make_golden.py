#!/usr/bin/env python3
"""Write the small deterministic model pairs used by the cross-platform golden test:
base/ft: bf16 with every simple record type; base4/ft4: fp16, fp32 and merged-LoRA tensors."""
import json, struct, sys
from pathlib import Path
import numpy as np

def bf16(x): return (np.asarray(x, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
def write(p, t):
    hdr, off, bl = {}, 0, []
    for n, (dt, a) in t.items():
        b = a.tobytes(); hdr[n] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}; off += len(b); bl.append(b)
    h = json.dumps(hdr, sort_keys=True).encode(); Path(p).write_bytes(struct.pack("<Q", len(h)) + h + b"".join(bl))

d = Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)
w = (rng.standard_normal((256, 512)) * 0.02).astype(np.float32)
dw = (rng.standard_normal(w.shape) * 1e-4 * (rng.random(w.shape) < 0.6)).astype(np.float32)
sp = np.array([0x0000, 0x8000, 0x0001, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0], dtype=np.uint16)
write(d / "base.safetensors", {"w": ("BF16", bf16(w)), "same": ("BF16", bf16(w[0])), "sp": ("BF16", sp)})
write(d / "ft.safetensors", {"w": ("BF16", bf16(w + dw)), "same": ("BF16", bf16(w[0])), "sp": ("BF16", sp[::-1].copy()),
                             "new": ("BF16", bf16(rng.standard_normal(9000))), "ids": ("I64", np.arange(16, dtype=np.int64))})

def lora(b, k, scale):
    m, n = b.shape
    return b + (rng.standard_normal((m, k)) @ rng.standard_normal((k, n)) * scale).astype(np.float32)
f16 = lambda x: x.astype(np.float16)
f32 = lambda x: x.astype(np.float32)
W = [(rng.standard_normal((320, 256)) * 0.02).astype(np.float32) for _ in range(5)]
b0 = (bf16(W[0]).astype(np.uint32) << 16).view(np.float32)
write(d / "base4.safetensors", {
    "enc.lora_bf16": ("BF16", bf16(b0)), "enc.lora_f16": ("F16", f16(W[1])), "enc.lora_f32": ("F32", W[2]),
    "enc.full_f16": ("F16", f16(W[3])), "enc.full_f32": ("F32", W[4])})
write(d / "ft4.safetensors", {
    "model.enc.lora_bf16": ("BF16", bf16(lora(b0, 2, 5e-4))), "model.enc.lora_f16": ("F16", f16(lora(f32(f16(W[1])), 1, 5e-4))),
    "model.enc.lora_f32": ("F32", lora(W[2], 2, 5e-4)),
    "model.enc.full_f16": ("F16", f16(W[3] + rng.standard_normal((320, 256)) * 1e-4)),
    "model.enc.full_f32": ("F32", f32(W[4] + rng.standard_normal((320, 256)) * 1e-4)),
    "model.new_f16": ("F16", f16(rng.standard_normal(9000))), "model.new_f32": ("F32", f32(rng.standard_normal(9000))),
    "model.widened": ("F32", f32(f16(rng.standard_normal(9000))))})
