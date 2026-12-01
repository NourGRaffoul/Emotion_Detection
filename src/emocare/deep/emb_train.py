r"""P4 on pre-computed frozen embeddings: the fusion head h_psi of eq. (6), trained per fold.

    min_psi 1/N sum_i E_omega[ CE( h_psi(omega_a z_i^a, omega_v z_i^v), y_i ) ] + lambda/2 ||psi||^2

z^a: learned softmax-weighted average over the 13 WavLM layers, then a projection; z^v: projected
ResNet-50 frame features. Architecture: learned null token per modality,
two-way cross-modal attention (MulT-style), masked mean pooling, MLP -> K logits.
Modality dropout omega masks every token of one modality (never both). AdamW = decoupled ridge.
"""
from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..eval.metrics import uar

log = logging.getLogger(__name__)


class CrossModalBlock(nn.Module):
    """x attends to y (queries from x, keys/values from y), then a feed-forward layer."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ln_q, self.ln_kv, self.ln_ff = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, y, y_valid):
        kv = self.ln_kv(y)
        h, _ = self.attn(self.ln_q(x), kv, kv, key_padding_mask=~y_valid)
        x = x + self.drop(h)
        return x + self.drop(self.ff(self.ln_ff(x)))


def _masked_mean(x, valid):
    w = valid.float().unsqueeze(-1)
    return (x * w).sum(1) / w.sum(1).clamp(min=1.0)


def sample_omega(avail_a, avail_v, p_a: float, p_v: float) -> torch.Tensor:
    """omega in {0,1}^2 per sample; a modality is only dropped if the other one is present."""
    B = avail_a.shape[0]
    da = (torch.rand(B, device=avail_a.device) < p_a) & avail_v
    dv = (torch.rand(B, device=avail_a.device) < p_v) & avail_a & ~da
    return torch.stack([~da, ~dv], 1).long()


@dataclass
class EmbArrays:
    """All clips, aligned with clip_ids.npy (embeddings) and with SplitData of the same clips."""
    A: np.ndarray  # (N, TA, L, DA) FLOAT16
    a_len: np.ndarray  # (N,)
    V: np.ndarray  # (N, TV, DV) FLOAT16
    v_mask: np.ndarray  # (N, TV) BOOL
    avail_a: np.ndarray  # (N,) BOOL, EFFECTIVE
    avail_v: np.ndarray  # (N,) BOOL
    y: np.ndarray  # (N,)

    def batch(self, idx, device):
        idx = np.sort(np.asarray(idx))  # SORTED INDEXING IS FASTER ON MEMMAPS
        Ta = self.A.shape[1]
        a_len = torch.from_numpy(self.a_len[idx].astype(np.int64)).to(device)
        avail_a = torch.from_numpy(self.avail_a[idx]).to(device)
        avail_v = torch.from_numpy(self.avail_v[idx]).to(device)
        a_valid = (torch.arange(Ta, device=device)[None] < a_len[:, None]) & avail_a[:, None]
        v_valid = torch.from_numpy(self.v_mask[idx]).to(device) & avail_v[:, None]
        return idx, {
            "a": torch.from_numpy(np.asarray(self.A[idx], dtype=np.float32)).to(device),
            "a_valid": a_valid,
            "v": torch.from_numpy(np.asarray(self.V[idx], dtype=np.float32)).to(device),
            "v_valid": v_valid,
            "avail_a": avail_a & a_valid.any(1),
            "avail_v": avail_v & v_valid.any(1),
            "y": torch.from_numpy(self.y[idx].astype(np.int64)).to(device),
        }


class EmbFusion(nn.Module):
    def __init__(self, n_layers, d_a, d_v, n_tok_a, n_tok_v, n_classes, d=256, heads=4, blocks=2, dropout=0.1):
        super().__init__()
        self.layer_w = nn.Parameter(torch.zeros(n_layers))
        self.a_proj = nn.Sequential(nn.LayerNorm(d_a), nn.Linear(d_a, d))
        self.v_proj = nn.Sequential(nn.LayerNorm(d_v), nn.Linear(d_v, d))
        self.null_a = nn.Parameter(torch.zeros(1, 1, d))
        self.null_v = nn.Parameter(torch.zeros(1, 1, d))
        self.pos_a = nn.Parameter(torch.zeros(1, n_tok_a + 1, d))
        self.pos_v = nn.Parameter(torch.zeros(1, n_tok_v + 1, d))
        self.mod_emb = nn.Parameter(torch.zeros(2, d))
        self.a_from_v = nn.ModuleList([CrossModalBlock(d, heads, dropout) for _ in range(blocks)])
        self.v_from_a = nn.ModuleList([CrossModalBlock(d, heads, dropout) for _ in range(blocks)])
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(dropout), nn.Linear(2 * d, d), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(d, n_classes))
        for p in (self.null_a, self.null_v, self.pos_a, self.pos_v, self.mod_emb):
            nn.init.normal_(p, std=0.02)

    def forward(self, b, omega=None):
        w = F.softmax(self.layer_w, dim=0)
        a = (b["a"] * w[None, None, :, None]).sum(2)  # (B, TA, DA)
        A, V = self.a_proj(a), self.v_proj(b["v"])
        a_valid, v_valid = b["a_valid"], b["v_valid"]
        if omega is not None:  # MODALITY DROPOUT
            a_valid = a_valid & omega[:, :1].bool()
            v_valid = v_valid & omega[:, 1:2].bool()
        B = A.shape[0]
        A = torch.cat([self.null_a.expand(B, -1, -1), A], 1)
        V = torch.cat([self.null_v.expand(B, -1, -1), V], 1)
        A = A + self.pos_a[:, : A.shape[1]] + self.mod_emb[0]
        V = V + self.pos_v[:, : V.shape[1]] + self.mod_emb[1]
        ones = torch.ones(B, 1, dtype=torch.bool, device=A.device)
        a_valid, v_valid = torch.cat([ones, a_valid], 1), torch.cat([ones, v_valid], 1)
        for fa, fv in zip(self.a_from_v, self.v_from_a):
            A, V = fa(A, V, v_valid), fv(V, A, a_valid)
        return self.head(torch.cat([_masked_mean(A, a_valid), _masked_mean(V, v_valid)], -1))


@torch.no_grad()
def predict(model, arr: EmbArrays, idx, device, bs: int = 256) -> np.ndarray:
    """Logits for clips `idx`, returned in the order of `idx`."""
    model.eval()
    idx = np.asarray(idx)
    out = np.zeros((len(idx), model.head[-1].out_features), np.float32)
    pos = {c: j for j, c in enumerate(idx)}
    for s in range(0, len(idx), bs):
        sidx, b = arr.batch(idx[s:s + bs], device)
        z = model(b).float().cpu().numpy()
        for j, c in enumerate(sidx):
            out[pos[c]] = z[j]
    return out


def train_fold(arr: EmbArrays, tr_idx, cal_idx, cfg: dict, n_classes: int, device, seed: int = 0):
    """Train on tr_idx, early-stop on cal UAR. Returns (best model, history)."""
    c, e = cfg["dl"], cfg["dl"]["emb"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EmbFusion(arr.A.shape[2], arr.A.shape[3], arr.V.shape[2], arr.A.shape[1], arr.V.shape[1], n_classes,
                      d=c["d_model"], heads=c["n_heads"], blocks=c["n_fusion_layers"], dropout=c["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=e["lr"], weight_decay=e["weight_decay"])
    bs = e["batch_size"]
    steps = e["epochs"] * math.ceil(len(tr_idx) / bs)
    warm = max(1, int(e["warmup_frac"] * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    md = c["modality_dropout"]
    best, best_state, bad, hist = -1.0, None, 0, []
    for epoch in range(e["epochs"]):
        model.train()
        perm = rng.permutation(np.asarray(tr_idx))
        run = 0.0
        for s in range(0, len(perm), bs):
            _, b = arr.batch(perm[s:s + bs], device)
            omega = sample_omega(b["avail_a"], b["avail_v"], md["a"], md["v"])
            loss = F.cross_entropy(model(b, omega), b["y"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item() * len(b["y"])
        z = predict(model, arr, cal_idx, device)
        score = uar(arr.y[cal_idx], z.argmax(1), n_classes)
        hist.append({"epoch": epoch, "train_loss": run / len(perm), "cal_uar": score})
        if score > best:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= e["patience"]:
                break
    model.load_state_dict(best_state)
    log.info("trained %d epochs, best cal UAR %.4f", len(hist), best)
    return model, hist
