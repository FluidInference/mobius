# Phonon-2.5 → Core ML / FluidAudio

Experimental conversion of [FermionResearch/Phonon-2.5](https://huggingface.co/FermionResearch/Phonon-2.5)
into FluidAudio's existing v3-family component contract. **No new inference runtime is required.**
The resulting directory loads through unmodified FluidAudio **0.17.3 and 0.17.7**:

```swift
let models = try AsrModels.loadLocal(from: directory, version: .v3,
                                     encoderComputeUnits: .cpuAndNeuralEngine)
```

`.v3` selects the tensor, vocabulary, blank-ID and decoder contract; the loaded
weights remain Phonon-2.5. A shipping catalog integration should use distinct IDs,
URLs and labels, with a macOS 15 / iOS 18 availability gate. Models are not bundled
inside this repository or the Swift package. A separate Phonon-2.5 model registry
entry is not yet present upstream.

## Upstream status (2026-10-27)

No open Phonon-2.5 PR was found in FluidAudio or möbius (including a listing of all
open PRs). The earlier [Phonon-2 conversion PR #111](https://github.com/FluidInference/mobius/pull/111)
was closed without merge. This directory adapts its palette/export recipe and the
existing v3/redux wrappers; see [ATTRIBUTION.md](ATTRIBUTION.md).

## Conversion

Validated on macOS 26.6.2, Apple M5, Python 3.11, PyTorch 2.7.0, NeMo 2.3.1 and
coremltools 9.0. `uv.lock` pins the complete environment. Python 3.11 is a deliberate
deviation from the historical 3.10.12 conversion environment.

```sh
uv sync --locked
# Download phonon-2.5.bps.tar.zst from the source repo at the revision in reports/m5-smoke.json.
# Archive SHA256: 1faa04053a472cabab3bc31d07f30c23f22906f71044ca10eb1f0de36d1f19a9
mkdir -p checkpoint
# The tested archive has four flat members: config.json, model.fermion,
# packed_manifest.json and bps_manifest.json. Inspect members before extraction.
tar -tf phonon-2.5.bps.tar.zst
tar -xf phonon-2.5.bps.tar.zst -C checkpoint
# model.fermion SHA256: 17cb62d08e751a41819eb779db089aa7ac4eb2bab433ba5c2991d8cbd3cfefb9

uv run python export_encoder.py --container checkpoint/model.fermion \
  --work build --audio public-16khz-audio.wav
# Neural Engine encoder: --exact-sigmoid is needed for transcripts identical to the GPU build (see below).
uv run python fivevalue_encoder.py --container checkpoint/model.fermion \
  --work build --mode sparse-g8 --exact-sigmoid --out-name Encoder
uv run python export_decoder_joint.py --container checkpoint/model.fermion --out build/components
uv run python stage_shared.py checkpoint/config.json build/components
# Optional smaller GPU file, named separately; stage it as Encoder.mlmodelc in its own model directory.
uv run python fivevalue_encoder.py --container checkpoint/model.fermion \
  --work build --mode lut3 --out-name EncoderGPU
uv run python -m unittest discover -s . -p "test_*.py" -v
```

The checkpoint already contains the architecture configuration and all weights.
`components.py` constructs the NeMo component tree directly: no redundant 2.5 GB
NVIDIA teacher download. Loading validates names, shapes, duplicate/missing
records and trailing bytes, and processes one tensor at a time. The three
prediction components use the checkpoint's own weights; reusing the teacher's
decoder/joint would be incorrect. Only the shared preprocessor is reused.

All **240** palettized encoder constants are checked bit-exact against the fp16
source. The other 24 five-value matrices are positional projections folded into
fixed-window constants. Output is a single 15-second encoder, with the same
`Preprocessor / Encoder / Decoder / JointDecisionv3` inputs and outputs as v3.

## Validation results

[Machine-readable report](reports/m5-smoke.json). Public data only: three
LibriSpeech smoke clips plus the first 20 members of each FLEURS test archive for
English, French, German and Spanish: **83 clips / 961 seconds**. This is not a full
corpus or leaderboard reproduction. WER uses one case/punctuation normalization
for both paths. Timings are from a SwiftPM debug probe and are diagnostic, not
isolated release benchmarks.

| Execution path | Encoder size | Cosine vs fp32 encoder | Normalized transcripts identical to fp32 | Numerical gate |
|---|---:|---:|---:|---|
| Sparse + CPU | 321 MB | 0.999985 | 10/12 (initial smoke set) | Cosine only; NRMSE not recorded |
| Sparse + Neural Engine | 321 MB | 0.997446 | 72/83 | **Fail**: NRMSE 0.0714 |
| Dense 3-bit + GPU | 253 MB | 0.999997 | 72/83 | Pass: NRMSE 0.00149 |

Full model directory: approximately **358 MB sparse / 290 MB dense**, not the
156 MB source download. Six malformed-container/packing tests pass; all 725
NeMo tensors load strictly. Two-, fifteen- and thirty-second silence inputs
produce empty output. A 43.74-second recording preserves four repeated utterances.
A warm complete sparse/ANE model reload took 0.76 seconds. First preparation was
much slower (117 seconds for the first full ANE probe; 179 seconds with a CPU
encoder), so an app needs an explicit preparation phase.

### Interpretation and remaining gates

- The conversion and reuse of the existing Swift backend are demonstrated.
- The GPU encoder passes the strict single-window numerical check. Its actual
  transcripts still differ in some cases from full-context NeMo. The relative
  contributions of fp16/runtime and window/decode differences are not isolated.
- The sparse encoder with the built-in silu/sigmoid **fails the retained** cosine
  >0.999 / NRMSE <0.05 gate on the Neural Engine. With `--exact-sigmoid` it passes
  (NRMSE 0.0020); see [Exact sigmoid on the Neural Engine](#exact-sigmoid-on-the-neural-engine).
- The 25-language model was exercised in four languages. The English-only 2.5
  checkpoint, the remaining languages, other chips and first-use experience in a
  signed app have not been validated here.
- The tested GPU component set is hosted at
  [Muesli-HQ/phonon-2.5-coreml](https://huggingface.co/Muesli-HQ/phonon-2.5-coreml/tree/a042ef89966d289df295709b58ffdabb50bd2510)
  (revision `a042ef89966d289df295709b58ffdabb50bd2510`), with source notices,
  CC-BY-4.0 terms and per-file SHA256 checksums. The Neural Engine component set
  (`sparse-g8 --exact-sigmoid`, otherwise the same files) is hosted at
  [ferdinandl007/phonon-2.5-ane-coreml](https://huggingface.co/ferdinandl007/phonon-2.5-ane-coreml/tree/a3de99843d5a0c69ea83ba83aa2ff60f28783da8)
  (revision `a3de99843d5a0c69ea83ba83aa2ff60f28783da8`), with the same notices and checksums.
- Automatic language detection only was tested. Explicit language hints/top-K
  filtering remain untested. A random joint trace-input comparison matched top-1
  blank but reported max top-K logit difference 1.0777; this has not yet been
  aligned by token or investigated. Full joint numerical parity is not claimed.

### Exact sigmoid on the Neural Engine

Measured on an Apple M3 Max, macOS 26.6.2, FluidAudio 0.18.4, same 83 public clips and the
same 15-second encoder reference (`encoder_ref_phonon25.npz`).

**Why lut3 cannot be the ANE encoder.** The ANE compiler rejects the 3-bit palette indices
(`ANECCompile() FAILED`) and Core ML runs all 1,382 encoder ops on the CPU. lut4, lut6 and
sparse-g8 compile (1,376 of 1,385 ops on the ANE). All three give bit-identical ANE outputs, so
the layout is not the source of the drift.

**Where the drift comes from.** Comparing the 120 layer-norm outputs against fp32 NeMo, the ANE
error grows inside the feed-forward blocks, not attention or convolution. In one feed-forward
block with the exact fp32 input, each op alone matches the GPU on the ANE (linear 0.00020,
silu 0.00021, integer matmul exact), and splitting the 4,096-term sum or rescaling by powers of
two changes nothing. The block drifts only once silu runs on the ANE inside the graph: the ANE
evaluates `silu` and `sigmoid` with a coarse built-in approximation, while its `exp` and division
are precise. Rewriting both to their definitions fixes it:

| Feed-forward block, layer 1 (NRMSE vs fp64) | GPU | ANE |
|---|---:|---:|
| built-in `silu` | 0.00021 | 0.00752 |
| `0.5 + 0.5 * tanh(x / 2)` | 0.00021 | 0.00435 |
| `x / (1 + exp(-x))` (`--exact-sigmoid`) | 0.00021 | **0.00065** |

`--exact-sigmoid` rewrites all 72 `silu` and 24 `sigmoid` ops (`exact_sigmoid.py`). Weights are
untouched: `weights/weight.bin` is byte-identical with and without it.

| Encoder | Device | Cosine vs fp32 | NRMSE vs fp32 | Encoder, 15 s window | Transcripts identical to the GPU build |
|---|---|---:|---:|---:|---:|
| Dense 3-bit (published) | GPU | 0.999997 | 0.0012 | 37 ms | — |
| sparse-g8, built-in sigmoid | ANE | 0.999546 | 0.0314 | 22 ms | 77/83 |
| **sparse-g8 `--exact-sigmoid`** | **ANE** | **0.999996** | **0.0020** | 29 ms | **83/83** |
| sparse-g8 `--exact-sigmoid` | GPU | 0.999996 | 0.0022 | 50 ms | — |
| sparse-g8 `--exact-sigmoid` | CPU | 0.999940 | 0.0107 | 734 ms | — |

Transcripts were compared word for word with the published GPU build's own output, not with
the fp32 references; three passes each gave the same text. WER against the references
(normalized): GPU build 6.18 %, ANE build 5.93 %.

End to end through `AsrManager` (encoder, decoder and joint, idle power subtracted, IOReport
energy counters): about **2.6–3.0 J per minute of audio** on the ANE against 18–23 J for the
GPU build, at 124–126× realtime (GPU build 111–119×). One host and 83 clips: indicative, not a
benchmark. The sparse encoder is slower than lut3 off the ANE (GPU 50 ms vs 37 ms, CPU 734 ms
vs 94 ms per window), so CPU-only configurations pay for it.

## Independent reference

`reference.py CHECKPOINT/model.fermion rows.json reference.json` runs fp32 NeMo
TDT decoding. `rows.json` contains `{id, path, language, ref}` objects. A standalone Swift package in `fluidaudio-probe/` pins FluidAudio 0.17.7;
`validate.py` compares its output with the independent reference. `validate_encoder.py MODEL.mlmodelc encoder_ref_phonon25.npz report.json
--units ane|gpu|cpu` preserves the strict numerical gate; failures still save their
measured metrics. Corpus-level checks must follow numerical checks, not replace
failed results silently.


## FluidAudio smoke reproduction

Use a scratch path outside the checkout and build sequentially when comparing
versions. The probe accepts `cpu`, `ane` or `gpu` **for the encoder**; decoder and
joint retain FluidAudio's CPU+Neural Engine defaults in every run. Stage each
encoder as `Encoder.mlmodelc` in a complete, separate component directory.

```sh
python fetch_fixtures.py /path/to/public-fixture-cache --per-language 20
uv run python reference.py checkpoint/model.fermion /path/to/public-fixture-cache/rows.json reference.json
swift build --package-path fluidaudio-probe --scratch-path /path/to/probe-cache --jobs 4
# Use the same arguments plus --show-bin-path to locate phonon-probe.
uv run python validate.py /path/to/phonon-probe /path/to/components \
  /path/to/public-fixture-cache/rows.json reference.json result.json --units ane
```

### Does newer FluidAudio resolve the ANE discrepancy?

No improvement was measured in **0.17.7**, the latest published release checked
on 2026-10-27. The encoder loaded by `AsrModels.loadLocal` produced **bit-identical
outputs (192,512 Float32 values)** in 0.17.3 and 0.17.7 on the same saved mel
input. Both fail the unchanged cosine >0.999 / NRMSE <0.05 gate. All **83/83 raw
transcripts** also match exactly between versions; per-language WER is unchanged.
The `loadLocal` implementation is unchanged between these releases. This rules
out an improvement from this version update on this host; it does not establish
the underlying numerical cause. [Exact comparison](reports/fluid-audio-version-comparison.json).

`phonon-probe encoder-parity MODEL_DIR ane FIXTURE_DIR parity.json` saves the raw
encoder output as `parity.json.f32`, alongside metrics and a gate result. Its
fixture directory contains little-endian Float32 `mel.f32` and `encoder.f32`
exported from `encoder_ref_phonon25.npz`, plus `metadata.json` with `mel_shape`,
`encoder_shape`, `mel_length` and `encoder_length`. This probe's Float64 reductions
explain the slight difference from the original NumPy Float32 printed metrics.
For a version-only comparison, copy the package to a separate experiment folder,
replace the exact dependency and report-version literals with 0.17.3, and rebuild
sequentially using the same scratch path. Keep artifacts and fixture inputs fixed.

### Feedback requested before leaving draft

- ~~Is this encoder activation drift expected for the sparse five-value ANE layout?~~
  It comes from the ANE's built-in silu/sigmoid, not the layout; `--exact-sigmoid` removes it.
- ~~Should we investigate a different ANE conversion layout?~~ Not needed; see
  [Exact sigmoid on the Neural Engine](#exact-sigmoid-on-the-neural-engine).
- What corpus/device coverage and artifact hosting do maintainers require before
  a follow-up FluidAudio registry PR?
