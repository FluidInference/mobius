"""The pack being converted (env PACK, default hi-mr-ur): paths, settings, languages and the ids each may write."""
import json, os
from pathlib import Path

ROOT = Path(__file__).parent
PACK = os.environ.get("PACK", "hi-mr-ur")
CKPT = ROOT / "upstream/checkpoints/float32" / PACK
TZF = ROOT / "upstream/models" / f"{PACK}.tzf"
BUILD = ROOT / "build" / ("" if PACK == "hi-mr-ur" else PACK)
BUILD.mkdir(parents=True, exist_ok=True)

CONFIG = json.loads((CKPT / "config.json").read_text())
RC, TEXT = CONFIG["runtime_config"], CONFIG["text_config"]
LANGS = [TEXT[f"lang.{i}"] for i in range(RC["n_langs"])]
TOKENS = json.loads((CKPT / "tokens.json").read_text())
IS_ZAP = CONFIG["architecture"] == "zapformer"
CONTEXT = RC.get("context", 2)


def weights_path():
    d = CKPT / "model.dequantized.safetensors"
    return d if d.exists() else CKPT / "model.safetensors"


def allowed(k, vocab):
    """Ids language `k` may write (model.rs): shared block + first block + its own, without letters others own."""
    shared, size = RC.get("shared", 0), RC.get("lang_size", 0)
    own = [set(TEXT.get(f"lang.{i}.own", "")) for i in range(len(LANGS))]
    theirs = set().union(*own) - own[k]
    first = shared + size if RC.get("first_block_all", 1) or k == 0 else shared
    ids = list(range(first)) + (list(range(shared + k * size, shared + (k + 1) * size)) if k else [])
    ok = [False] * vocab
    for i in (i for i in ids if i < vocab):  # the runtime file pads the vocabulary with unused rows
        ok[i] = not (i < len(TOKENS) and set(TOKENS[i]) & theirs)
    return ok
