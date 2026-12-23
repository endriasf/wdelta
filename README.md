# wdelta

[![tests](https://github.com/endriasf/wdelta/actions/workflows/tests.yml/badge.svg)](https://github.com/endriasf/wdelta/actions/workflows/tests.yml)

Lossless compression for fine-tuned models. A fine-tune is stored as a delta against its
base model, so it downloads and stores at a fraction of its size, and is restored
byte-for-byte.

> **Status: experimental (v0.4).** The file format may still change before 1.0. Keep your
> original files until you have verified a restore, and don't use it as your only copy of
> anything you need to keep long term.

## What it can and cannot do

**It can:**

- Shrink a fine-tuned model to 5–54% of its size when the base model it was fine-tuned from is
  available (bf16 safetensors, tested on 10 fine-tunes from 4 base models).
- Shrink fine-tunes made by a **merged LoRA adapter** or by **abliteration** much further: 0.2–3%
  of the original size on the ten full models tested. It detects these by itself.
- Handle bf16, fp16 and fp32 weights, also when the base uses a different one of the three.
- Restore the fine-tune bit-for-bit. Nothing is approximated: every restored shard is checked
  against the SHA-256 of the original.
- Compress weights without a base model: bf16 to about 66.5%, fp32 to about 83%, fp16 to about
  85%. For bf16 that matches single-model tools such as ZipNN and DFloat11; it does not beat them.
- Pin the exact base: the packed model records the base's Hub repo and commit, plus a hash of
  every base tensor it uses, so a wrong or modified base is rejected instead of producing a
  different model.
- Pack and restore whole Hugging Face models (weights, config, tokenizer), download the base
  automatically, and hand the restored folder to `transformers`.

**It cannot:**

- **Help much without the right base.** Savings come from the base model. A model trained from
  scratch, or compared against the wrong base, gets the base-less result at best.
- **Guess the right version of the base.** Authors sometimes replace a base model's weights. One
  fine-tune in the table above packs to 0.28% against the version it was made from and to 79%
  against today's version. wdelta warns when a base explains almost nothing; pick the older
  version with `--base-revision`.
- **Promise a fixed ratio.** The result depends on how far the fine-tune moved from its base:
  0.2% for an abliterated model, 52% for Mistral-7B-Instruct-v0.1. The more the training
  changed the weights, the less there is to gain. fp32 fine-tunes save less than bf16 ones,
  because the last digits of each fp32 weight are close to random.
- **Make downloads smaller if you don't already have the base.** Restoring needs the base; if
  it isn't on your machine it is downloaded too. The saving is largest when many fine-tunes
  share one base you already have.
- **Compress quantized weights.** int8, 4-bit and other quantized tensors are stored
  uncompressed. GGUF and other non-safetensors formats are not supported.
- **Reduce memory or speed up inference.** It is a storage and transfer format, like zip.
  Models are fully restored before loading. It is not quantization.
- **Restore a model whose base has disappeared.** If the base is deleted from the Hub and you
  have no copy, the fine-tune can't be restored.
- **Prove where a file came from.** The hashes detect corruption and a wrong base. They are not
  signatures: anyone can build a valid `.wdz` of a different model. Trust a packed model only as
  much as you trust its source.
- **Vouch for untested model types.** Testing covered dense transformer LLMs (Qwen3, Mistral,
  Llama 3.1, 7B–70B). Mixture-of-experts, vision and diffusion models are untested. LoRA
  support was tested on nine full models, abliteration on one.
- **Pack LoRA models quickly.** Finding the adapter's pattern takes time: packing a merged-LoRA
  8B model ran at 16 MB/s on 2 CPU cores (about 17 minutes), against 65–110 MB/s for most
  others. Unpacking is not affected.
- **Match zstd's speed.** Decoding runs at about 125–300 MB/s on 2 CPU cores, well below
  general-purpose decompressors such as zstd, which typically decode at over 1 GB/s.

Whole-model packing (`wdelta-model pack`) compresses every `*.safetensors` file in the model
folder and its subfolders, and copies every other file (`.bin`, `.pt`, `.onnx`, config,
tokenizer, ...) **without compression**, so a repo that also ships `pytorch_model.bin` copies of
its weights will pack to a much larger size. The command lists any large uncompressed files.
Hidden files and folders (names starting with `.`, such as `.gitattributes`) are not packed.

## How well it works

Measured on real fine-tunes, compressed against the base model named on each model card.
Sizes are % of the original file; every wdelta output was restored and checked byte-for-byte.

| Fine-tune | Base | BitX | FM-Delta | wdelta 0.3 | wdelta 0.4 |
| --- | --- | --- | --- | --- | --- |
| Huihui-Qwen3-8B-abliterated-v2 | Qwen3-8B | 10.62% | not run | 7.87% | **0.18%** (16.4 GB → 29 MB) |
| Meta-SecAlign-8B-merged (LoRA, fp16) | Llama-3.1-8B-Instruct | not run | not run | not supported | **1.72%** (16.1 GB → 277 MB) |
| Llama-3.1-SuperNova-Lite | Llama-3.1-8B-Instruct | 22.33% | 16.26% | 13.96% | **13.25%** |
| WebExplorer-8B | Qwen3-8B | 40.71% | not run | 29.06% | **28.49%** |
| OpenHermes-2.5-Mistral-7B | Mistral-7B-v0.1 | 46.18% | not run | 34.05% | **33.72%** |
| zephyr-7b-beta | Mistral-7B-v0.1 | 49.82% | not run | 37.75% | **37.16%** |
| Goedel-Prover-V2-8B | Qwen3-8B | 50.99% | not run | 40.23% | **39.27%** |
| Mistral-7B-Instruct-v0.1 | Mistral-7B-v0.1 | 62.37% | not run | 53.44% | **51.87%** |
| Llama-3.1-Nemotron-70B-Instruct | Llama-3.1-70B-Instruct | 17.66% | not run | **7.38%** (141 GB → 10.4 GB) | not rerun |
| Llama-3.1-8B-Instruct-MetaSecAlign (bf16) | Llama-3.1-8B-Instruct | 12.68% | 7.66% | **5.34%** | not rerun |
| KernelLLM | Llama-3.1-8B-Instruct | 47.60% | 39.11% | **35.40%** | not rerun |

The large gains of 0.4 are limited to fine-tunes whose change is low-rank (the first two rows).
On ordinary full fine-tunes 0.4 is 1–5% smaller than 0.3.

More merged-LoRA models, each by a different author, packed with 0.4.0 unless noted:

| Merged-LoRA model | Base | Format | Original | wdelta |
| --- | --- | --- | --- | --- |
| nairanu6115/tinyllama-erp-merged | TinyLlama-1.1B-Chat-v1.0 | fp16 | 2.2 GB | 0.33% |
| zhuaQian/my_lora_cause_model1 | TinyLlama-1.1B-Chat-v1.0 | fp32 | 4.4 GB | 0.73% |
| HarithSami/qwen2.5-7b-instruct-arabic-yt-merged | Qwen2.5-7B-Instruct | bf16 | 15.2 GB | 0.95% |
| Offlin33er/qwen25-coder-7b-solidity-audit-v3-merged | Qwen2.5-Coder-7B-Instruct | bf16 | 15.2 GB | 1.52% |
| vindows/qwen2.5-7b-text-to-sql-merged | Qwen2.5-7B-Instruct | fp16 | 15.2 GB | 1.72% |
| Xerror/Mimi-Chatbot-OFFICIAL_merged_16bit | Mistral-7B-Instruct-v0.2 | bf16 | 14.5 GB | 2.37% |
| Shahin43/qwen3-4b-pi-warehouse-rl-lora-merged-v2 | Qwen3-4B | bf16 | 8.0 GB | 2.72% |
| jiangcongtao/autotrain-Phi3-mini-4k-instruct-merged | Phi-3-mini-4k-instruct at `ff07dc0` | fp16 | 7.6 GB | 0.28% (0.4.1) |

- **BitX** ([ZipLLM](https://github.com/ds2-lab/ZipLLM), NSDI 2026) at its default zstd
  level 3. ZipLLM's own code was run on the three Llama-3.1-8B fine-tunes and matched our
  reimplementation (used for the other rows) or gave slightly larger output. At zstd level 19
  on MetaSecAlign, BitX reaches 10.11%.
- **FM-Delta** ([NeurIPS 2024](https://github.com/ningwanyi/FM-Delta)), run from its
  published C++ coder. It has no bf16 type; bf16 weights were passed as its float16 type,
  which gives identical integer deltas for its sign-magnitude mapping.
- **Without a base model**, wdelta falls back to exponent coding and reaches about 66.5% on
  Qwen3-8B, the same as single-model tools such as ZipNN and DFloat11. The gains above come
  entirely from having the base.

All runs used 2-vCPU machines.
The scripts in `benchmarks/` reproduce every number.

## What makes it different

All delta compressors for fine-tunes rely on the same fact: fine-tuning moves most weights only
a little, so a fine-tune is mostly predictable from its base. They differ in how they measure
"a little" and how they encode it.

| | Difference it encodes | How it encodes it |
| --- | --- | --- |
| BitX / ZipLLM | bitwise XOR of base and fine-tune | zstd (a general-purpose byte compressor) on two byte streams |
| FM-Delta | integer difference (fpzip mapping) | range coder on the difference's bit length, low bits stored raw |
| wdelta | integer difference from the base weight, or from a low-rank prediction when that is better | rANS entropy coder, statistics conditioned on the predicted weight's exponent |

wdelta's gains come from four choices:

1. **It measures change as a number, not as a bit pattern.** XOR is small only when the two
   values share most of their bits. A weight that moves from 1.0 to 0.99609375, the very next
   bf16 value below it, flips 8 of its 16 bits under XOR (`0x3F80 ^ 0x3F7F = 0x00FF`) because it
   crosses a power of two. As an integer step it is simply −1. Fine-tuning moves millions of
   weights across exponent boundaries, and XOR pays for every one of them.
2. **It uses a coder built for this data.** zstd looks for repeated byte sequences, which
   weight deltas rarely contain. wdelta instead counts how often each delta occurs and codes
   each one with close to the minimum number of bits those counts allow (entropy coding with
   rANS).
3. **It conditions on the base weight.** The same numerical change is a different number of
   steps depending on the weight's size: large weights have coarse steps, small weights fine
   ones. wdelta keeps separate statistics for each base exponent, so deltas of small weights
   and of large weights are each coded with their own probabilities. FM-Delta does not condition
   on the base weight, and stores the low bits of each delta uncoded.
4. **It recognises low-rank changes.** Merging a LoRA adapter changes millions of weights, but
   all of those changes come from two small matrices. wdelta recovers matrices that explain the
   change, predicts every weight from them, and codes only the rare rounding differences.

How much each choice contributes varies by model; we have not published a per-step breakdown.
The total effect is in the table above.

## How it works

This describes the delta coding for bf16. fp16 and fp32 work the same way with their own bit
layouts; a base in a different format is first rounded to the fine-tune's format. A bf16 number
is 16 bits: 1 sign bit, 8 exponent bits and 7 mantissa bits.

**1. Map each weight to an ordered integer.** Each 16-bit pattern `u` is mapped to an integer
`ord(u)` (0–65535) such that a larger float always gets a larger integer, and neighbouring
bf16 values get neighbouring integers, including across zero and across powers of two. The
mapping is one-to-one, so it is exactly reversible.

**2. Take the difference.** For each weight, `d = ord(fine-tune) − ord(prediction)`: the number
of steps between the prediction and the real value, counted away from zero. The prediction is the
base weight, or the base weight plus a low-rank correction (below).

**3. Turn differences into symbols.** Each `d` becomes one of up to 143 symbols:

- −15 to +15 each get their own symbol. These cover most weights.
- Larger values get a symbol for their sign, bit length and next bit, followed by their
  remaining low bits written as-is. Those bits are close to random, so modelling them gains
  almost nothing.

**4. Entropy-code the symbols, per base exponent.** Weights are processed in chunks of
4,194,304. For each chunk, wdelta counts how often each symbol occurs for each base exponent
and stores those counts as small tables (12-bit precision, only non-zero entries). It then
codes every symbol with the table for its base weight's exponent, using rANS, an entropy coder
that spends close to the theoretical minimum number of bits for those counts. Four rANS states
are interleaved so the CPU can work on several symbols at once.

Decoding reverses the steps. The decoder already has the base, so it knows which table to use
for each weight before reading its symbol. Chunks are independent, so they are encoded and
decoded in parallel on all cores.

**Low-rank correction.** A quick look at a sample of each matrix shows whether its change could be
low-rank. If so, wdelta fits `change ≈ U × V` with up to 256 components:

- The file only shows each changed weight after rounding. That still says which narrow interval
  the true change lies in, so the fit alternates between the best low-rank matrix and moving
  every entry back into its interval. This recovers the adapter much better than a plain SVD.
- Rank and precision of `U` and `V` are chosen by the total size they lead to. They are stored in
  the file, entropy-coded as well.
- Each weight is predicted as `base + U × V`, rounded. How close the sum was to a rounding
  boundary is used as extra context, since that is where mistakes happen.
- It is used only if the result is smaller, and is just as lossless: the prediction decides the
  size, never the restored value. The decoder uses a fixed order of basic floating-point
  operations, so every platform computes the same prediction.

**Other record types.** Each tensor in a shard is stored one of four ways, normally the
smallest:

- **Reference:** identical to the base tensor. Only its name and the base tensor's hash are
  stored.
- **Delta:** the coding above, for tensors whose base has the same name and number of weights. A
  different name prefix is accepted (`wav2vec2_bert.encoder.x` for `encoder.x`). If only the number
  of rows differs, as when tokens were added to the vocabulary, the shared rows are coded this way.
- **Exponent:** for tensors with no usable base (new tensors, a resized vocabulary, or no
  base at all). Exponents are entropy-coded (they carry most of the redundancy in trained
  weights); the sign and mantissa bits are stored as-is. This gives the base-less results.
- **Raw:** everything else (integers, quantized and very small tensors, the file header).

An fp32 file that only holds bf16 or fp16 values is coded as the smaller format, without loss.
Files written by v0.3 can still be read; v0.3 cannot read files written by v0.4. Files in which a
table has fewer rows than the base's need v0.4.1 or newer.

**The file.** A `.wdz` file holds the original safetensors header, one record per tensor, a
128-bit xxh3 hash of each base tensor it depends on, and the SHA-256 of the original file. On
decode, every base tensor is hashed and compared before use, and the restored file is checked
against the SHA-256; any mismatch is an error and no output is left behind.

**Measuring it honestly.** During development, gains were estimated as cross-entropies (model
fitted on one part of a tensor, scored on another) so larger context tables could not look good
by overfitting. The final numbers in this README are actual file sizes, every one restored and
checked. `research/entropy_study.py` is the analysis script used for those estimates.

## Prior work

wdelta builds on known ideas:

- **fpzip** (Lindstrom and Isenburg, 2006) maps floats to integers and codes residuals.
- **[FM-Delta](https://github.com/ningwanyi/FM-Delta)** (Ning et al., NeurIPS 2024) applies
  that mapping to fine-tuned vs pre-trained weights.
- **[ULPack](https://arxiv.org/abs/2610.14184)** (Ashok, NeurIPS 2026) codes order-preserving
  integer deltas with interleaved rANS conditioned on the reference weight's exponent.
  wdelta's coder was developed independently and closely matches that design, so the
  compression advantages above should be expected of ULPack too. We found no public ULPack
  code, so it is not compared.
- **[ZipLLM / BitX](https://github.com/ds2-lab/ZipLLM)** (Wang et al., NSDI 2026) codes the
  XOR of the two weights with zstd, and showed how much hub storage fine-tunes take.
- **[ERE](https://arxiv.org/abs/2305.18425)** (Ryu et al., 2023) stores fine-tunes as low-rank
  approximations of their change, and **[PHLoRA](https://arxiv.org/abs/2509.10971)** and
  **[LoRD](https://github.com/thomasgauthier/LoRD)** extract LoRA adapters from full checkpoints.
  These are lossy: they restore a similar model, not the same bytes.

The delta coder is engineering rather than a new method. Using a low-rank fit as the *prediction*
for a lossless coder, fitted to rounding intervals, is something we did not find published, but we
have not made a full literature search. wdelta also adds a multithreaded, open implementation
for bf16, fp16 and fp32, a container that pins the exact base (commit and per-tensor
hashes), automatic base download, direct use with Hugging Face transformers, and prebuilt
binaries for macOS, Windows and Linux.

## Install

**Prebuilt binaries:** download the archive for your system from the
[latest release](https://github.com/endriasf/wdelta/releases/latest) (macOS Apple Silicon and
Intel, Windows x64, Linux x64). It contains the `wdelta` command-line codec.

**Python package (whole-model pack/unpack), from source:**

```bash
cargo build --release
mkdir -p python/wdelta/bin && cp target/release/wdelta python/wdelta/bin/
pip install ./python[hub]
```

On Windows, copy `target\release\wdelta.exe` instead. Without the `[hub]` extra, base
models are downloaded over plain HTTPS. Requires Rust 1.85 or newer to build.

## Use

```bash
# compress a fine-tune against its base (local folders or Hugging Face repo ids)
wdelta-model pack my-org/my-finetune --base meta-llama/Llama-3.1-8B-Instruct -o packed/

# if the base model was updated after the fine-tune was made, name the version to use
wdelta-model pack my-org/my-finetune --base org/base --base-revision ff07dc0 -o packed/

# restore it; the base is downloaded automatically at the exact commit recorded at pack time
wdelta-model unpack packed/ -o restored/
```

```python
import wdelta
from transformers import AutoModelForCausalLM

path = wdelta.from_pretrained("packed/")      # local folder or a Hub repo holding a packed model
model = AutoModelForCausalLM.from_pretrained(path)
```

The low-level codec works on single safetensors files:

```bash
wdelta encode BASE_DIR model-00001-of-00004.safetensors out.wdz   # base "none" for no base
wdelta decode BASE_DIR out.wdz restored.safetensors               # omit output to verify only
wdelta info out.wdz                                               # which base a file needs
```

`from_pretrained` unpacks once into `~/.cache/wdelta` (override with `WDELTA_CACHE`) and
returns the folder on later calls. Every restored shard is checked against the SHA-256
recorded at pack time, and every base tensor against a hash stored in the packed file, so a
wrong or modified base is rejected instead of producing a different model. Gated base models
(for example Meta's Llama) need `HF_TOKEN` set.

## What a packed model contains

- `*.safetensors.wdz`: one compressed file per safetensors file, at the same path. A file in a
  subfolder (for example `unet/`) is coded against the same subfolder of the base when the
  base has one, otherwise against the base's top-level weights.
- every other file of the original, copied as-is (config, tokenizer, `.bin` files, ...)
- `wdelta.json`: the base model's repo id and commit, and the size and SHA-256 of every file.
  Unpacking checks all of them.

## Testing

```bash
./run_tests.sh                      # Rust tests, golden cross-platform check, Python tests, fuzz test
WDELTA_NET_TESTS=1 ./run_tests.sh   # also packs and restores Qwen3-0.6B from the Hub (~3 GB)
```

The tests check every one of the 65,536 bf16 values as both base and target, every possible
delta, special values (±0, ±inf, NaN, subnormals), every record type, a wrong or incomplete
base, and thousands of truncated or corrupted files, which must fail with a clear error and
leave no output behind. A golden check requires every platform to restore reference files made on
Linux (v0.3 and v0.4 formats) byte-for-byte, and to produce the same bf16 file byte-for-byte. CI runs all of it on macOS (Apple Silicon and
Intel), Windows and Linux on every push.

## License

Apache License 2.0. See [LICENSE](LICENSE).
