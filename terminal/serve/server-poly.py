"""server-poly.py — the serve entry point for the vendored strata-poly engine (M3 Part C).

strata-poly speaks Strata's own `--serve` protocol (GEN / GENI / T / INFO — engine/src/poly/main.cpp),
so this reuses serve/server.py's whole serving layer (StrataEngine, Service, the OpenAI/Anthropic
handlers, the tokenizer/template, vision plumbing, GPU/env helpers) by importing it. server.py is
imported, never modified.

Two seams adapt Strata's serving to strata-poly, both here:

1. Engine arguments. server.py's engine_args() dispatches by model kind, and qwen4_kind.is_qwen4()
   is true for any config whose arch is qwen4exp_q4_lite — which a poly Qwen4 config is — so it would
   append Strata's Qwen4 sidecar/Loop/picture flags, which strata-poly rejects (an unknown flag is
   exit 2). So engine_args() is replaced with the poly start: the run config's args verbatim, exactly
   what install_qwen4_poly wrote (--model --max-context --kv --kv-resident --expert-profile
   --conversation-cache-mib, and --no-draft when the draft layer is off).

2. The image_pad key. strata-poly's GENI line requires `image_pad=<id>` — the token whose runs in the
   ids are the pictures' places (poly/main.cpp parse_gen: a GENI with pad < 0 is "ERR bad request");
   Strata's own engines infer it, so server.py's sampling_keys() never emits it. sampling_keys() is
   wrapped to append ` image_pad=<id>`, resolved once from the config's tokenizer vocab.json (the
   <|image_pad|> token). A text GEN ignores the key (the pad check is GENI-only), so appending it to
   every request is safe; with no <|image_pad|> in the tokenizer nothing is added (vision off, text
   unaffected).

Run it the way server.py is run (the run script for a poly config points here):
    python serve/server-poly.py --engine strata --config strata-<model>.json --port 8080
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Run as a script (python serve/server-poly.py) as well as a module: put terminal/ and terminal/tools
# on the path exactly as serve/server.py does, so `from serve import server` resolves.
ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from serve import server

# seam 1: strata-poly takes the run config's args verbatim — no kind-specific flags are appended.
def _poly_engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    return list(cfg.get("args") or [])


server.engine_args = _poly_engine_args


# seam 2: the image_pad key strata-poly's GENI requires.
def _resolve_image_pad(tokenizer_dir) -> int | None:
    """The <|image_pad|> token id from the config's tokenizer vocab.json, or None (vision off)."""
    if not tokenizer_dir:
        return None
    try:
        vocab = json.loads((Path(str(tokenizer_dir)) / "vocab.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for probe in ("<|image_pad|>", "\U000F0E04"):
        if probe in vocab:
            try:
                return int(vocab[probe])
            except (TypeError, ValueError):
                return None
    return None


_POLY_IMAGE_PAD: int | None = None

_orig_sampling_keys = server.StrataEngine.sampling_keys


def _poly_sampling_keys(sampling, **kw) -> str:
    keys = _orig_sampling_keys(sampling, **kw)
    if _POLY_IMAGE_PAD is not None:
        keys += f" image_pad={_POLY_IMAGE_PAD}"
    return keys


server.StrataEngine.sampling_keys = staticmethod(_poly_sampling_keys)


def _resolve_image_pad_from_argv() -> None:
    """Resolve the pad id once, before the server starts, from the --config's tokenizer."""
    global _POLY_IMAGE_PAD
    cfg_path = None
    argv = sys.argv
    for i, a in enumerate(argv):
        if a == "--config" and i + 1 < len(argv):
            cfg_path = argv[i + 1]
    if not cfg_path:
        return
    try:
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    _POLY_IMAGE_PAD = _resolve_image_pad(cfg.get("tokenizer"))


if __name__ == "__main__":
    _resolve_image_pad_from_argv()
    sys.exit(server.main())