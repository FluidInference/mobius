"""Host side of TinyASR on Core ML: greedy and beam TDT search, long audio. The Swift port follows this file."""
import os
from dataclasses import dataclass, field
import coremltools as ct, numpy as np
from common import WINDOW, pad, round_up
from reference import CKPT, LANGS, ROOT, TEXT, fbank
import json

BEAM, MAX_SYMBOLS, FRAME = 4, 5, 640
LEAD, TAIL = int(os.environ.get("LEAD", 0)) * FRAME, int(os.environ.get("TAIL", 20)) * FRAME  # the runtime adds 0.8 s after every piece; silence before one cost Marathi 1.5-3 points WER
CAPACITY = (WINDOW - 7) // 16 * 16 * 160 + 7 * 160 - LEAD - TAIL  # samples of audio per window

@dataclass
class Hyp:
    ctx: tuple
    h: np.ndarray
    c: np.ndarray
    out: np.ndarray = None
    logp: float = 0.0
    toks: tuple = ()
    times: tuple = ()
    pending: bool = False

@dataclass
class Word:
    text: str
    start: float
    end: float

class TinyAsr:
    def __init__(self, encoder="encoder-skew-int4", unit="CPU_AND_GPU"):
        load = lambda n, u: ct.models.CompiledMLModel(str(ROOT / f"build/{n}.mlmodelc"), getattr(ct.ComputeUnit, u))
        self.enc, self.dec, self.joint = load(encoder, unit), load("decoder", "CPU_ONLY"), load("joint", "CPU_ONLY")
        self.tokens = json.loads((CKPT / "tokens.json").read_text())

    def encode(self, samples, lang):
        y, m, n = pad(fbank(round_up(samples)))
        o = self.enc.predict({"features": y, "mask": m, "language": np.array([lang], np.int32)})["encoder"]
        return o[0, :, 0].T[:n].astype(np.float32).copy()

    def advance(self, hyps, lang):
        """Feed each hypothesis' newest token to the decoder."""
        if not hyps: return
        t, h, c = np.zeros((BEAM, 2), np.int32), np.zeros((BEAM, 512), np.float32), np.zeros((BEAM, 512), np.float32)
        for i, y in enumerate(hyps): t[i], h[i], c[i] = y.ctx, y.h, y.c
        o = self.dec.predict({"tokens": t, "language": np.array([lang], np.int32), "h": h, "c": c})
        for i, y in enumerate(hyps):
            y.out, y.h, y.c, y.pending = o["projected"][i].copy(), o["h_out"][i].copy(), o["c_out"][i].copy(), False

    def start(self, lang):
        y = Hyp((-1, 0), np.zeros(512, np.float32), np.zeros(512, np.float32)); self.advance([y], lang); return y

    def probs(self, frame, hyps, lang):
        d = np.zeros((BEAM, 512), np.float32)
        for i, y in enumerate(hyps): d[i] = y.out
        o = self.joint.predict({"encoder": frame[None], "decoder": d, "language": np.array([lang], np.int32)})
        return o["token_logprobs"], o["duration_logprobs"]

    def greedy(self, enc, lang):
        y, i, run = self.start(lang), 0, 0
        while i < len(enc):
            lt, ld = self.probs(enc[i], [y], lang)
            tok = int(lt[0].argmax())
            if tok == 0: d, run = 1 + int(ld[0, 1:].argmax()), 0
            else:
                d = int(ld[0].argmax())
                y.toks += (tok,); y.times += (i,); y.ctx = (y.ctx[1], tok); self.advance([y], lang)
                run = run + 1 if d == 0 else 0
                if run >= MAX_SYMBOLS: d, run = 1, 0
            i += d
        return list(y.toks), list(y.times)

    def beam(self, enc, lang):
        T = len(enc); buckets, done = [[] for _ in range(T)], []
        def push(lst, y):
            for o in lst:
                if o.toks == y.toks:
                    o.logp = float(np.logaddexp(o.logp, y.logp)); return
            lst.append(y)
        if T: buckets[0] = [self.start(lang)]
        for i in range(T):
            cur, buckets[i] = buckets[i], None
            for _ in range(MAX_SYMBOLS + 1):
                if not cur: break
                cur = sorted(cur, key=lambda y: -y.logp)[:BEAM]
                self.advance([y for y in cur if y.pending], lang)
                lt, ld = self.probs(enc[i], cur, lang); stay = []
                for n, y in enumerate(cur):
                    top = np.argsort(-lt[n], kind="stable")[:BEAM]
                    cand = [(y.logp + float(lt[n, k]) + float(ld[n, d]), int(k), d) for k in top for d in range(5) if k or d]
                    for score, k, d in sorted(cand, key=lambda q: -q[0])[:BEAM]:
                        z = Hyp(y.ctx, y.h, y.c, y.out, score, y.toks, y.times)
                        if k: z.toks, z.times, z.ctx, z.pending = y.toks + (k,), y.times + (i,), (y.ctx[1], k), True
                        push(stay if d == 0 else done if i + d >= T else buckets[i + d], z)
                cur = stay
            for y in cur:  # still on this frame after the limit: forced on by one frame
                if y.pending: self.advance([y], lang)
                push(done if i + 1 >= T else buckets[i + 1], y)
        best = max(done, key=lambda y: y.logp, default=None)
        g = self.greedy(enc, lang)  # a beam can prefer writing nothing; keep greedy if it lost most of the text
        return g if best is None or len(best.toks) * 2 < len(g[0]) else (list(best.toks), list(best.times))

    def words(self, ids, times, offset):
        out = []
        for k, t in zip(ids, times):
            p, s = self.tokens[k], offset + t * FRAME / 16000
            if out and not p.startswith("▁"): out[-1].text += p; out[-1].end = s
            else: out.append(Word(p.replace("▁", ""), s, s))
        return [w for w in out if w.text]

    def transcribe(self, x, lang, beam=True):
        """Any length. A full window is cut at the last sentence end, else at the longest pause; the rest is heard
        again with 1 s (after a sentence) or 4 s of audio before it, whose own words are dropped."""
        ends = tuple(".?!…។؟" + TEXT.get(f"lang.{lang}.ends", ""))
        out, at, ctx = [], 0, 0
        while at < len(x):
            a = max(0, at - ctx); b = min(len(x), a + CAPACITY); full = b < len(x)
            enc = self.encode(np.concatenate([np.zeros(LEAD, np.float32), x[a:b], np.zeros(TAIL, np.float32)]), lang)
            ws = self.words(*(self.beam if beam else self.greedy)(enc, lang), (a - LEAD) / 16000)
            ws = [w for w in ws if w.start >= at / 16000 - 0.02] if ctx else ws
            if not full or len(ws) < 2: out += ws; at, ctx = b, 0; continue
            j = next((j for j in range(len(ws) - 2, -1, -1) if ws[j].text.rstrip('"»').endswith(ends)), None)
            ctx = 16000
            if j is None:
                gaps = [ws[n + 1].start - ws[n].end for n in range(len(ws) - 1)]
                j, ctx = (int(np.argmax(gaps)) if max(gaps) > 0 else len(ws) - 2), 64000
            cut = int((ws[j].end + ws[j + 1].start) / 2 / 0.04 + 0.5) * FRAME
            out += ws[:j + 1]; at = max(cut, at + FRAME)
        return " ".join(w.text for w in out)
