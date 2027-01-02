#!/bin/zsh
# fetch_packs.sh PACK...: float checkpoint and published runtime file at the pinned revision
cd ${0:A:h}; R=$(cat upstream/REVISION); U=https://huggingface.co/TelegramMessenger/TinyASR/resolve/$R
for p in $@; do (
  d=upstream/checkpoints/float32/$p; mkdir -p $d
  for f in config.json tokens.json tokenizer/own.json model.safetensors eou_head.dequantized.safetensors; do mkdir -p $d/${f:h}; curl -fsSL --retry 3 -o $d/$f $U/checkpoints/float32/$p/$f || rm -f $d/$f; done
  curl -fsSL --retry 3 -o upstream/models/$p.tzf.gz $U/models/$p.tzf.gz && gunzip -kf upstream/models/$p.tzf.gz; echo done $p
) & done; wait
