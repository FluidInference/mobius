# TinyASR hi-mr-ur to Core ML

Converts the Hindi, Marathi and Urdu model of TelegramMessenger/TinyASR (Hugging Face revision
`688bb321efd4609a4ff1378647faba0a6ce4e48e`) for FluidAudio's `TinyAsrManager`.

| Model | Weights | Runs on | Size |
|---|---|---|---|
| encoder-skew-int4 | the published INT4 codes and scales, stored exactly (iOS 18) | GPU | 34 MB |
| encoder-skew | fp16 (iOS 17) | Neural Engine | 116 MB |
| decoder, joint | the published INT8 codes and scales, stored exactly; fp32 compute | CPU | 4.6 MB |

## Layout

Scripts expect, next to them and untracked: `upstream/` (checkpoint, training code, `models/hi-mr-ur.tzf(.gz)`,
`models/silero_vad.onnx`) and `rust/` (github.com/dkaraush/tinyasr at 82df8aaa with `pub mod model` in
`src/lib.rs` and `rust-examples/*.rs` copied to `examples/`).

## Steps

1. `python check_torch.py hi` compares the fixed-window encoder with the upstream PyTorch encoder and the runtime.
2. `python convert.py skew` writes the fp16 encoder. `python convert.py skew iOS18` then `python pack_int4.py`
   writes the INT4 one.
3. `python convert_decoder.py` writes the decoder and joint.
4. `xcrun coremlcompiler compile build/NAME.mlpackage build/`
5. `python check_coreml.py skew CPU_AND_NE` checks tensors and transcripts.
6. `CLIPS=audio_large python check_host.py hi` runs the whole pipeline, long recordings included, against the
   runtime. `fetch_audio.py` downloads the FLEURS recordings.

## Results

Encoder error against unpadded PyTorch (21 recordings): INT4 on GPU 0.14% NRMSE, fp16 on Neural Engine 0.48%; greedy
tokens identical on all 21.

Full FLEURS test sets in FluidAudio (`tinyasr-benchmark`, beam of 4), WER / CER in percent:

| Language mode | Recordings | fp16, Neural Engine | INT4, GPU | TinyASR runtime |
|---|---|---|---|---|
| Hindi, Devanagari (`hi-Deva`) | 418 | 11.79 / 7.41 | 11.84 / 7.43 | 11.73 / 7.34 |
| Hindi, English words in Latin (`hi`) | 418 | 13.39 / 13.11 | 13.37 / 13.10 | 13.14 / 12.71 |
| Marathi, Devanagari (`mr-Deva`) | 1015 | 20.60 / 9.87 | 20.61 / 9.85 | 20.40 / 9.62 |
| Marathi, English words in Latin (`mr`) | 1015 | 22.25 / 15.45 | 22.29 / 15.52 | 21.91 / 15.06 |
| Urdu (`ur`) | 299 | 15.82 / 6.66 | 15.79 / 6.67 | 15.79 / 6.64 |

`hi` and `mr` write English words in Latin letters, which FLEURS transcripts spell in Devanagari; `hi-Deva` and `mr-Deva`
match the transcripts' script.

## What did not work

- Recompressing the encoder to INT8 or 6-bit changed transcripts (16 to 19 of 21 identical). Reusing the published
  INT4 codes is smaller and exact.
- About half of the INT4 encoder's operations fall back to the CPU on the Neural Engine. Use the GPU for it.
- fp16 compute in the decoder changed tokens on 16 of 209 recordings.
- Silence before the audio cost Marathi 1.5 to 3 WER points. Only trailing silence is added.
