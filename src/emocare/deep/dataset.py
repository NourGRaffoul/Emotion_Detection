"""Audio-visual dataset for P4. Uses the *same* corrupted inputs as the convex pipeline:
audio is corrupted on the fly from the index's deterministic parameters, faces come from the
crops written during feature extraction (paths.crops/cond/{clip_id}.npz)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..data.corruptions import corrupt_audio
from ..features.audio import load_audio

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class AVDataset(Dataset):
    def __init__(self, meta, y, crops_dir, cfg, train: bool, wav_lookup: dict):
        """meta: SplitData.meta (index rows merged with effective availability)."""
        self.rows = meta.to_dict("records")
        self.y = np.asarray(y)
        self.crops_dir = Path(crops_dir)
        self.sr = cfg["features"]["sample_rate"]
        self.max_len = int(cfg["dl"]["max_audio_sec"] * self.sr)
        self.n_frames = cfg["features"]["video"]["n_frames"]
        self.size = cfg["features"]["video"]["crop_size"]
        self.train = train
        self.wav_lookup = wav_lookup
        self._babble_cache: dict = {}

    def _load(self, cid):  # BABBLE TALKERS (PICKLABLE)
        if cid not in self._babble_cache:
            if len(self._babble_cache) > 64:
                self._babble_cache.clear()
            self._babble_cache[cid] = load_audio(self.wav_lookup[cid], self.sr)
        return self._babble_cache[cid]

    def __len__(self):
        return len(self.rows)

    def _audio(self, row, rng):
        if not row["avail_a"]:
            return np.zeros(self.max_len, np.float32), 0
        x = load_audio(row["wav_path"] or row["video_path"], self.sr)
        x = corrupt_audio(x, row, self._load)
        if len(x) > self.max_len:
            start = rng.integers(0, len(x) - self.max_len + 1) if self.train else (len(x) - self.max_len) // 2
            x = x[start:start + self.max_len]
        n = len(x)
        x = (x - x.mean()) / (x.std() + 1e-7)  # PER-UTTERANCE NORMALISATION
        out = np.zeros(self.max_len, np.float32)
        out[:n] = x
        return out, n

    def _video(self, row):
        T, S = self.n_frames, self.size
        p = self.crops_dir / f"{row['clip_id']}.npz"
        if not row["avail_v"] or not p.exists():
            return np.zeros((T, S, S, 3), np.uint8), np.zeros(T, bool)
        z = np.load(p)
        fr, mk = z["frames"][:T], z["mask"][:T].astype(bool)
        if len(fr) < T:  # PAD SHORT VIDEOS
            fr = np.concatenate([fr, np.zeros((T - len(fr), S, S, 3), np.uint8)])
            mk = np.concatenate([mk, np.zeros(T - len(mk), bool)])
        return fr, mk

    def __getitem__(self, i):
        row = self.rows[i]
        rng = np.random.default_rng(None if self.train else i)
        wav, n = self._audio(row, rng)
        fr, mk = self._video(row)
        frames = torch.from_numpy(fr).permute(0, 3, 1, 2).float() / 255.0
        if self.train and rng.random() < 0.5:
            frames = frames.flip(-1)
        frames = (frames - IMAGENET_MEAN) / IMAGENET_STD
        return {
            "wav": torch.from_numpy(wav),
            "wav_len": torch.tensor(n, dtype=torch.long),
            "frames": frames,
            "frame_mask": torch.from_numpy(mk),
            "avail_a": torch.tensor(bool(row["avail_a"]) and n > 0),
            "avail_v": torch.tensor(bool(row["avail_v"]) and bool(mk.any())),
            "y": torch.tensor(int(self.y[i]), dtype=torch.long),
            "idx": torch.tensor(i, dtype=torch.long),
        }
