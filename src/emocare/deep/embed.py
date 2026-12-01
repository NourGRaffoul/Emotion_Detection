"""Frozen-encoder embeddings for P4, computed once on a GPU.

With frozen encoders g_phi^m (dl.freeze_*), their outputs never change during training, so we
compute them once and train only the fusion head h_psi on top: minutes per fold instead of hours.

  audio : WavLM-Base+ hidden states of ALL layers (embeddings + 12 transformer layers), on the
          clip's assigned-condition audio (same corruption as everywhere else), average-pooled in
          time from 50 Hz to dl.emb.audio_token_hz -> (T_a <= max_audio_sec * hz, 13, 768) fp16.
          Keeping every layer lets the head learn the layer weighting (Pepino et al.).
  vision: ImageNet ResNet-50 (fc removed) on each saved face crop (cond variant), upsampled to
          dl.emb.video_size -> (n_frames, 2048) fp16 + frame mask.
Missing modalities (a_i^m = 0) are stored as zeros with length / mask 0.

Files in paths.emb: clip_ids.npy, audio.npy (N, T_a, 13, 768), audio_len.npy, video.npy
(N, T_v, 2048), video_mask.npy, meta.json.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..data.corruptions import corrupt_audio
from ..features.audio import load_audio

log = logging.getLogger(__name__)
WAVLM_HZ = 50  # WAVLM FRAME RATE AT 16 KHZ


def wav_path(cremad_root, clip_id: str) -> str:
    """Audio location rebuilt from the clip id, so the index's (Windows) paths are not needed."""
    return str(Path(cremad_root) / "AudioWAV" / f"{clip_id}.wav")


@torch.no_grad()
def embed_audio(rows: list[dict], cfg: dict, cremad_root, out_dir: Path, device) -> None:
    from transformers import AutoModel
    c, e = cfg["dl"], cfg["dl"]["emb"]
    sr = cfg["features"]["sample_rate"]
    model = AutoModel.from_pretrained(c["audio_encoder"]).to(device).eval()
    n_layers, hidden = model.config.num_hidden_layers + 1, model.config.hidden_size
    pool = max(1, int(round(WAVLM_HZ / e["audio_token_hz"])))
    max_tok = int(np.ceil(c["max_audio_sec"] * e["audio_token_hz"]))
    max_len = int(c["max_audio_sec"] * sr)
    N = len(rows)
    A = np.lib.format.open_memmap(out_dir / "audio.npy", mode="w+", dtype=np.float16,
                                  shape=(N, max_tok, n_layers, hidden))
    lens = np.zeros(N, np.int32)
    babble: dict = {}

    def load_babble(cid):
        if cid not in babble:
            if len(babble) > 64:
                babble.clear()
            babble[cid] = load_audio(wav_path(cremad_root, cid), sr)
        return babble[cid]

    t0 = time.time()
    use_amp = device.type == "cuda"
    for i, row in enumerate(rows):
        A[i] = 0
        if not row["avail_a"]:
            continue
        x = load_audio(wav_path(cremad_root, row["clip_id"]), sr)
        x = corrupt_audio(x, row, load_babble)
        if len(x) > max_len:  # CENTRE CROP, AS AT TEST TIME
            s = (len(x) - max_len) // 2
            x = x[s:s + max_len]
        if len(x) < int(0.1 * sr):
            continue
        x = (x - x.mean()) / (x.std() + 1e-7)  # PER-UTTERANCE NORMALISATION
        wav = torch.from_numpy(np.ascontiguousarray(x)).float().to(device)[None]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            hs = model(wav, output_hidden_states=True).hidden_states  # LAYERS X (1, T, H)
        h = torch.stack(hs, 0)[:, 0].float()  # (L, T, H)
        h = F.avg_pool1d(h.permute(0, 2, 1), kernel_size=pool, stride=pool, ceil_mode=True)  # (L, H, T')
        h = h.permute(2, 0, 1)  # (T', L, H)
        t = min(h.shape[0], max_tok)
        A[i, :t] = h[:t].half().cpu().numpy()
        lens[i] = t
        if (i + 1) % 500 == 0:
            log.info("audio %d/%d (%.0fs)", i + 1, N, time.time() - t0)
    A.flush()
    np.save(out_dir / "audio_len.npy", lens)


@torch.no_grad()
def embed_video(rows: list[dict], cfg: dict, crops_dir: Path, out_dir: Path, device) -> None:
    import torchvision.models as tvm
    e = cfg["dl"]["emb"]
    T = cfg["features"]["video"]["n_frames"]
    net = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
    net.fc = torch.nn.Identity()
    net = net.to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    N = len(rows)
    V = np.zeros((N, T, 2048), np.float16)
    M = np.zeros((N, T), bool)
    t0, missing = time.time(), 0
    use_amp = device.type == "cuda"
    for i, row in enumerate(rows):
        p = Path(crops_dir) / f"{row['clip_id']}.npz"
        if not row["avail_v"]:
            continue
        if not p.exists():
            missing += 1
            continue
        z = np.load(p)
        fr, mk = z["frames"][:T], z["mask"][:T].astype(bool)
        x = torch.from_numpy(fr).to(device).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(e["video_size"], e["video_size"]), mode="bilinear", align_corners=False)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            f = net((x - mean) / std)
        V[i, :len(fr)] = f.float().cpu().numpy().astype(np.float16)
        M[i, :len(fr)] = mk
        if (i + 1) % 1000 == 0:
            log.info("video %d/%d (%.0fs)", i + 1, N, time.time() - t0)
    if missing:
        log.warning("%d clips marked as having video have no crop file; treated as missing video", missing)
    np.save(out_dir / "video.npy", V)
    np.save(out_dir / "video_mask.npy", M)


def run_embedding(meta, cfg: dict, cremad_root, crops_dir, out_dir: Path, device, which=("audio", "video")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = meta.to_dict("records")
    np.save(out_dir / "clip_ids.npy", np.array(meta["clip_id"].astype(str).tolist(), dtype=str))  # PLAIN UNICODE, NO PICKLE
    if "video" in which:
        embed_video(rows, cfg, crops_dir, out_dir, device)
    if "audio" in which:
        embed_audio(rows, cfg, cremad_root, out_dir, device)
    with open(out_dir / "meta.json", "w") as f:
        json.dump({"audio_encoder": cfg["dl"]["audio_encoder"], "vision_encoder": "resnet50",
                   "audio_token_hz": cfg["dl"]["emb"]["audio_token_hz"], "n_clips": len(rows)}, f, indent=2)
