#!/bin/zsh
# score_pack.sh PACK FLEURS CODE: fp16 (Neural Engine), int4 (GPU) and Telegram's runtime over the FLEURS test set, side by side.
cd ${0:A:h}; p=$1; l=$2; c=$3; O=build/$p/score; B=${CLI:?path to a release build of fluidaudiocli}; mkdir -p $O/$l
.venv/bin/python - $l $O/$l <<'P'
import sys, soundfile as sf
from pathlib import Path
for w in Path("fleurs").glob(f"{sys.argv[1]}-*.wav"): sf.read(w, dtype="float32")[0].astype("<f4").tofile(f"{sys.argv[2]}/{w.stem}.f32")
P
for e in fp16 int4; do nice $B tinyasr-benchmark --$e --audio-dir fleurs --prefix $l --language $c --model-dir build/$p/models --output $O/$e-$c.tsv 2>&1 | grep -E 'WER|rror' | sed "s/^/$e /" & done
f=($O/$l/*.f32); for s in 0 1 2; do a=(); for ((i=s+1;i<=$#f;i+=3)); do a+=($c:$f[i]); done; nice rust/target/release/examples/long upstream/models/$p.tzf upstream/models/silero_vad.onnx 4 $a > $O/runtime-$c-$s.tsv & done; wait
cat $O/runtime-$c-[0-2].tsv > $O/runtime-$c.tsv; CLIPS=fleurs .venv/bin/python -W ignore score_tsv.py $O/{fp16,int4,runtime}-$c.tsv
