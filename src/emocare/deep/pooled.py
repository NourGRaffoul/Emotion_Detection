r"""Fixed (non-learned) pooling of the frozen-encoder embeddings into one vector per clip, so the
*convex* chain P1 -> P2 -> P3 can run on the same frozen WavLM / ResNet features as the deep model.

  audio: mean over the valid 5 Hz tokens, then the plain average over the chosen WavLM layers
         (the deep model's learned layer weights stayed close to uniform, so a uniform average is
         the natural fixed choice) -> 768-d
  video: mean of the ResNet-50 features over the valid face frames -> 2048-d
Clips without the modality (no tokens / no valid frame) get NaN rows, which assemble() turns into
a_i^m = 0 exactly like a missing eGeMAPS / blendshape row.
"""
from __future__ import annotations

import numpy as np


def parse_layers(spec: str, n_layers: int) -> np.ndarray:
    """'all' | '0-7' | '0,4,8' -> sorted layer indices."""
    if spec in ("all", "", None):
        return np.arange(n_layers)
    out = set()
    for part in str(spec).split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    idx = np.array(sorted(out))
    if idx.min() < 0 or idx.max() >= n_layers:
        raise ValueError(f"layers {spec!r} outside 0..{n_layers - 1}")
    return idx


def pool_audio(A, lens, layers=None, chunk: int = 256) -> np.ndarray:
    """A: (N, T, L, D) (memmap is fine), lens: (N,) valid tokens. Returns (N, D) float32, NaN rows
    where lens == 0."""
    N, T, L, D = A.shape
    layers = np.arange(L) if layers is None else np.asarray(layers)
    out = np.full((N, D), np.nan, np.float32)
    lens = np.asarray(lens)
    for s in range(0, N, chunk):
        a = np.asarray(A[s:s + chunk], dtype=np.float32)[:, :, layers]  # (N, T, L, D)
        ln = lens[s:s + chunk]
        m = (np.arange(T)[None] < ln[:, None]).astype(np.float32)  # (N, T)
        tot = np.einsum("nt,ntld->nd", m, a) / len(layers)  # SUM OVER TOKENS, MEAN OVER LAYERS
        ok = ln > 0
        out[s:s + chunk][ok] = tot[ok] / ln[ok, None]
    return out


def pool_video(V, mask) -> np.ndarray:
    """V: (N, T, D), mask: (N, T) bool. Returns (N, D) float32, NaN rows without a valid frame."""
    V = np.asarray(V, dtype=np.float32)
    m = np.asarray(mask, bool).astype(np.float32)
    n = m.sum(1)
    out = np.full((V.shape[0], V.shape[2]), np.nan, np.float32)
    ok = n > 0
    out[ok] = np.einsum("nt,ntd->nd", m[ok], V[ok]) / n[ok, None]
    return out
