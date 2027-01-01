"""Save the first FLEURS test clips of one language from a partial archive download."""
import io, sys, tarfile, urllib.request as u, zlib
lang, n, out, end = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
base = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{lang}/"
req = u.Request(base + "audio/test.tar.gz", headers={"Range": f"bytes=0-{end}", "User-Agent": "python"})
raw = zlib.decompressobj(31).decompress(u.urlopen(req, timeout=100).read())
tsv = u.urlopen(base + "test.tsv", timeout=30).read().decode().splitlines()
text = {r.split("\t")[1]: r.split("\t")[2] for r in tsv}
got = 0
try:
    for m in tarfile.open(fileobj=io.BytesIO(raw), mode="r|"):
        name = m.name.rsplit("/", 1)[-1]
        if m.isfile() and name in text and got < n:
            data = raw[m.offset_data:m.offset_data + m.size]
            if len(data) < m.size: break
            open(f"{out}/{lang}-{got}.wav", "wb").write(data)
            open(f"{out}/{lang}-{got}.txt", "w").write(text[name]); got += 1
except tarfile.ReadError: pass
print(lang, got)
