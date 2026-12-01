r"""Training loop for P4

    min_Phi 1/N sum_i E_omega[ CE( h_psi(omega_a g_a(x_i^a), omega_v g_v(x_i^v)), y_i ) ] + lambda/2 ||Phi||^2

solved locally with AdamW (decoupled weight decay plays the role of the ridge term).
Early stopping on cal-split UAR; logits for cal/test are exported for P2 + evaluation.
"""
from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..eval.metrics import uar
from .dataset import AVDataset
from .model import AVFusionModel, sample_omega

log = logging.getLogger(__name__)


def _to(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _param_groups(model, c):
    enc, head = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (enc if n.startswith(("audio.backbone", "vision.backbone")) else head).append(p)
    groups = [{"params": head, "lr": c["lr_head"]}]
    if enc:
        groups.append({"params": enc, "lr": c["lr_encoder"]})
    return groups


@torch.no_grad()
def predict_logits(model, loader, device, amp):
    model.eval()
    out, idx = [], []
    for batch in loader:
        batch = _to(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            z = model(batch)
        out.append(z.float().cpu())
        idx.append(batch["idx"].cpu())
    order = torch.cat(idx).argsort()
    return torch.cat(out)[order].numpy()


def train_p4(cfg: dict, splits: dict, crops_dir: Path, wav_lookup: dict, out_dir: Path, n_classes: int):
    c = cfg["dl"]
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device(c["device"] if torch.cuda.is_available() or c["device"] == "cpu" else "cpu")
    amp = bool(c["amp"]) and device.type == "cuda"

    ds = {s: AVDataset(splits[s].meta, splits[s].y, crops_dir, cfg, train=(s == "train"), wav_lookup=wav_lookup)
          for s in splits}
    dl = {s: DataLoader(ds[s], batch_size=c["batch_size"], shuffle=(s == "train"), num_workers=c["num_workers"],
                        pin_memory=device.type == "cuda", drop_last=(s == "train"))
          for s in ds}

    model = AVFusionModel(cfg, n_classes).to(device)
    opt = torch.optim.AdamW(_param_groups(model, c), weight_decay=c["weight_decay"])
    total = c["epochs"] * len(dl["train"])
    warm = max(1, int(c["warmup_frac"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    n_tr = sum(p.numel() for n, p in model.named_parameters() if n in trainable)
    log.info("P4: %d trainable parameters, device=%s, amp=%s", n_tr, device, amp)

    best, bad, history = -1.0, 0, []
    for epoch in range(c["epochs"]):
        model.train()
        t0, run = time.time(), 0.0
        for step, batch in enumerate(dl["train"]):
            batch = _to(batch, device)
            omega = sample_omega(batch["avail_a"], batch["avail_v"], c["modality_dropout"]["a"], c["modality_dropout"]["v"])
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(batch, omega), batch["y"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
        z = predict_logits(model, dl["cal"], device, amp)
        score = uar(splits["cal"].y, z.argmax(1), n_classes)
        history.append({"epoch": epoch, "train_loss": run / max(1, len(dl["train"])), "cal_uar": score,
                        "time_s": time.time() - t0})
        log.info("epoch %d  loss %.4f  cal UAR %.4f  (%.0fs)", epoch, history[-1]["train_loss"], score, history[-1]["time_s"])
        if score > best:
            best, bad = score, 0
            torch.save({k: v for k, v in model.state_dict().items() if k in trainable or not k.startswith(("audio.backbone", "vision.backbone"))},
                       out_dir / "best_trainable.pt")
        else:
            bad += 1
            if bad >= c["patience"]:
                log.info("early stopping")
                break

    model.load_state_dict(torch.load(out_dir / "best_trainable.pt", map_location=device), strict=False)
    for s in ("cal", "test"):
        z = predict_logits(model, dl[s], device, amp)
        np.savez(out_dir / f"logits_{s}.npz", logits=z, y=splits[s].y, clip_ids=splits[s].clip_ids.astype(str),
                 groups=splits[s].eval_groups.astype(str), actors=splits[s].actors)
    return history
