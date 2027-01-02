# TinyASR to Core ML

Converts language packs of TelegramMessenger/TinyASR, its spoken-language detector (`tinylid`) and its paragraph model
(`tinypar`), Hugging Face revision `688bb321efd4609a4ff1378647faba0a6ce4e48e`, for FluidAudio's `TinyAsrManager`.

`PACK=name` selects the pack; `packs.py` reads what differs from its published config. One pack of each kind is converted
and checked:

| Pack | Encoder | Decoder | Search |
|---|---|---|---|
| `hi-mr-ur`, `en-ru-uk` | Zipformer2 | convolution + LSTM | TDT |
| `en-es-it-pt` | Zipformer2 | convolution | RNN-T, no durations |
| `ko` | Zapformer | two convolutions, context 6 | TDT |

| Model | Weights | Runs on | Size per pack |
|---|---|---|---|
| encoder_int4 | the published INT4 and INT8 codes and scales, stored exactly (iOS 18) | GPU | 34 to 40 MB |
| encoder_fp16 | fp16 (iOS 17) | Neural Engine | 116 to 128 MB |
| decoder, joint | the published INT8 codes and scales, stored exactly (several small layers of `ko` stay fp32); fp32 compute | CPU | 5 to 7 MB |
| end_of_turn | fp32, in `en-ru-uk` and `en-es-it-pt` | CPU | under 1 MB |

`hi-mr-ur` on Hugging Face keeps the decoder and joint of the first version of these scripts. `convert_pack.py` also
stores the vocabulary's unused rows, which can never be written, so its files are larger; transcripts are the same.

## Layout

Scripts expect, next to them and untracked: `upstream/` (`REVISION` with the revision above, `train/`, and in `models/`
`silero_vad.onnx`, `tinylid.bin`, `tinypar.tpar`), and `rust/` (github.com/dkaraush/tinyasr at 82df8aaa with
`rust-examples/lib.rs.patch` applied and `rust-examples/*.rs` copied to `examples/`, built in release mode).
`extract_fleurs.py LANG` unpacks `fleurs_download/LANG.tar.gz`, with the transcripts in `LANG.tsv`, to `fleurs/`.

## Steps

1. `./fetch_packs.sh ko` downloads a pack.
2. `PACK=ko python convert_pack.py encoder fp16`, `... encoder int4` and `... search` write the models and `pack.json`.
3. `mkdir -p build/ko/models`, then for each: `xcrun coremlcompiler compile build/ko/NAME.mlpackage build/ko/models/`
4. `PACK=ko python check_zap.py WAV` compares the PyTorch rewrite with the runtime, and
   `PACK=ko python check_units.py encoder_fp16 CLIP CPU_AND_NE` the Core ML encoder.
   `check_torch.py` does the first for `hi-mr-ur`, on recordings from `fetch_audio.py`.
5. `CLI=path/to/fluidaudiocli ./score_pack.sh ko ko_kr ko` scores both encoders and the runtime on FLEURS.
   `check_eou.py` compares end-of-turn answers.
6. `python lid_convert.py`, then `python check_lid.py`; `python par_convert.py`. FluidAudio's
   `testParagraphsMatchTheReferenceRuntime` compares paragraphs with the output of `rust-examples/para.rs`.

## Results

Cosine similarity of the encoder output to the runtime's: 0.9998 (`ko`) and 0.9999 (`en-ru-uk`, `en-es-it-pt`) on both
the Neural Engine and the GPU.

Full FLEURS test sets in FluidAudio (`tinyasr-benchmark`, beam of 4), WER / CER in percent:

| Pack | Language | Recordings | fp16, Neural Engine | INT4, GPU | TinyASR runtime |
|---|---|---|---|---|---|
| `en-ru-uk` | English | 647 | 9.63 / 5.11 | 9.63 / 5.09 | 9.76 / 5.20 |
| `en-ru-uk` | Russian | 775 | 8.58 / 3.72 | 8.57 / 3.71 | 8.62 / 3.67 |
| `en-ru-uk` | Ukrainian | 750 | 7.54 / 2.99 | 7.58 / 2.99 | 7.78 / 3.05 |
| `en-es-it-pt` | English | 647 | 11.28 / 6.20 | 11.29 / 6.19 | 11.29 / 6.22 |
| `en-es-it-pt` | Spanish | 908 | 6.78 / 3.31 | 6.80 / 3.32 | 6.87 / 3.31 |
| `en-es-it-pt` | Italian | 865 | 6.85 / 3.31 | 6.85 / 3.31 | 6.84 / 3.27 |
| `en-es-it-pt` | Portuguese | 919 | 8.73 / 4.34 | 8.73 / 4.33 | 8.78 / 4.32 |
| `ko` | Korean | 382 | 11.56 / 3.45 | 11.55 / 3.46 | 11.39 / 3.34 |
| `hi-mr-ur` | Hindi, Devanagari (`hi-Deva`) | 418 | 11.77 / 7.37 | 11.82 / 7.40 | 11.73 / 7.34 |
| `hi-mr-ur` | Hindi, English words in Latin (`hi`) | 418 | 13.43 / 13.25 | 13.41 / 13.23 | 13.14 / 12.71 |
| `hi-mr-ur` | Marathi, Devanagari (`mr-Deva`) | 1015 | 20.55 / 9.79 | 20.56 / 9.80 | 20.40 / 9.62 |
| `hi-mr-ur` | Marathi, English words in Latin (`mr`) | 1015 | 22.23 / 15.51 | 22.20 / 15.45 | 21.91 / 15.06 |
| `hi-mr-ur` | Urdu (`ur`) | 299 | 15.84 / 6.67 | 15.83 / 6.69 | 15.79 / 6.64 |

`hi` and `mr` write English words in Latin letters, which FLEURS transcripts spell in Devanagari; `hi-Deva` and `mr-Deva`
match the transcripts' script. The language detector and the paragraph model give the runtime's answer on 60 of 60
recordings and 4 of 4 texts.

## What did not work

- `ConvTranspose2d` with a stride of 4 (Zapformer) is computed wrongly on the Neural Engine: cosine 0.73. A 1x1
  convolution and a reshape give the right result.
- The built-in sigmoid and SiLU are about ten times less precise on the Neural Engine than the same functions written with
  `exp`.
- `tinylid`'s published float checkpoint is not what the runtime runs: converted, it disagreed on 7 of 60 recordings.
  `lid_weights.py` reads the 4-bit file instead.
- Recompressing the encoder to INT8 or 6-bit changed transcripts (16 to 19 of 21 identical). Reusing the published
  INT4 codes is smaller and exact.
- About half of the INT4 encoder's operations fall back to the CPU on the Neural Engine. Use the GPU for it.
- fp16 compute in the decoder changed tokens on 16 of 209 recordings.
- Silence before the audio cost Marathi 1.5 to 3 WER points. Only trailing silence is added.
