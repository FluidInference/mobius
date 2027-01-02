"""score_tsv.py TSV...: WER/CER (score.py rules) of transcripts, split at the encoder's 15.1 s window."""
import os, sys
import soundfile as sf
from reference import ROOT
from score import Rate
d = ROOT / os.environ.get("CLIPS", "audio")
for p in sys.argv[1:]:
    r = [Rate(), Rate(), Rate()]
    for line in open(p).read().splitlines():
        n, t = line.split("\t"); s, human = sf.info(d / f"{n}.wav").duration, (d / f"{n}.txt").read_text(); r[s > 15.1].add(human, t); r[2].add(human, t)
    print(p.split("/")[-1], "| short", r[0], "| long", r[1], "| all", r[2])
