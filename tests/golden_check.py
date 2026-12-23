#!/usr/bin/env python3
"""
Cross-platform check against golden files made on Linux and committed to the repo:
  1. decoding every committed .wdz (v0.3 and v0.4 formats) must give exactly the original file
  2. encoding the bf16 pair must give exactly the committed .wdz (same bytes on every OS)
  3. encoding the fp16/fp32/LoRA pair must restore exactly and come out about as small as the
     committed file (the low-rank fit may differ slightly between CPUs, so not the same bytes)
usage: golden_check.py WDELTA_BIN
"""
import subprocess, sys, tempfile
from pathlib import Path

g = Path(__file__).parent / "golden"
w = sys.argv[1]
t = Path(tempfile.mkdtemp())

def run(*a): subprocess.run([w, *map(str, a)], check=True, capture_output=True)
def restores(base, wdz, original):
    run("decode", g / base, wdz, t / "out")
    return (t / "out").read_bytes() == (g / original).read_bytes()

ok = {
    "decode v0.3 file": restores("base.safetensors", g / "ft-v3.wdz", "ft.safetensors"),
    "decode v0.4 file": restores("base.safetensors", g / "ft.wdz", "ft.safetensors"),
    "decode v0.4 fp16/fp32/LoRA file": restores("base4.safetensors", g / "ft4.wdz", "ft4.safetensors"),
}
run("encode", g / "base.safetensors", g / "ft.safetensors", t / "ft.wdz")
ok["encode is byte-identical to Linux"] = (t / "ft.wdz").read_bytes() == (g / "ft.wdz").read_bytes()
run("encode", g / "base4.safetensors", g / "ft4.safetensors", t / "ft4.wdz")
ratio = (t / "ft4.wdz").stat().st_size / (g / "ft4.wdz").stat().st_size
ok["fp16/fp32/LoRA encode restores"] = restores("base4.safetensors", t / "ft4.wdz", "ft4.safetensors")
ok[f"fp16/fp32/LoRA encode size ({ratio:.4f} of golden)"] = 0.97 < ratio < 1.03
for k, v in ok.items(): print(f"golden {k}: {'ok' if v else 'FAILED'}")
sys.exit(0 if all(ok.values()) else 1)
