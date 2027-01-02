"""extract_fleurs.py LANG: whole FLEURS test split from fleurs_download/ -> fleurs/LANG-N.wav/.txt"""
import sys, tarfile
from pathlib import Path
l = sys.argv[1]; R = Path(__file__).parent; n = 0
text = {r.split("\t")[1]: r.split("\t")[2] for r in (R / f"fleurs_download/{l}.tsv").read_text().splitlines()}
with tarfile.open(R / f"fleurs_download/{l}.tar.gz") as t:
    for m in t:
        k = m.name.rsplit("/", 1)[-1]
        if not m.isfile() or k not in text: continue
        (R / f"fleurs/{l}-{n}.wav").write_bytes(t.extractfile(m).read()); (R / f"fleurs/{l}-{n}.txt").write_text(text[k]); n += 1
print(l, n, "of", len(text))
