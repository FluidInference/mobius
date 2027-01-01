import unicodedata

def norm(t):
    t = unicodedata.normalize("NFKC", t).lower()
    return "".join(" " if unicodedata.category(c)[0] in "PSZ" else c for c in t if unicodedata.category(c) != "Cf").split()

def dist(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]

class Rate:
    """Word and character error rate against the human transcript, punctuation ignored."""
    def __init__(self): self.w = self.c = self.nw = self.nc = 0
    def add(self, want, got):
        a, b = norm(want), norm(got)
        self.w += dist(a, b); self.nw += len(a)
        a, b = " ".join(a), " ".join(b)
        self.c += dist(a, b); self.nc += len(a)
    def __str__(self): return f"{100 * self.w / self.nw:.2f}/{100 * self.c / self.nc:.2f}"
