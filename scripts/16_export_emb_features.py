"""Hybrid (convex on deep features), step 1: pool the frozen embeddings of scripts/12 into
one vector per clip and save them as ordinary feature tables, next to eGeMAPS / blendshapes:

    data/features/audio_wavlm_cond.parquet    768-d  WavLM-Base+ (time mean, uniform layer average)
    data/features/video_resnet_cond.parquet  2048-d  ResNet-50 face features (mean over valid frames)

Run where data/emb exists (Colab, after cell "2. Frozen-encoder embeddings"), ~2-4 min:
    python scripts/16_export_emb_features.py [--layers all|0-7] [--audio-name wavlm] [--out DIR]
Then the convex outer CV runs unchanged on them (scripts/11 with features.p1_audio_set=wavlm
and/or features.p1_video_set=resnet), on the same folds as the deep model.
"""
import time

import numpy as np
import pandas as pd

from _common import setup

from emocare.config import path
from emocare.convex.data import assemble, load_features
from emocare.data.index import load_index
from emocare.deep.pooled import parse_layers, pool_audio, pool_video
from emocare.io import save_table


def extra(p):
    p.add_argument("--layers", default="all", help="WavLM layers to average: all | 0-7 | 0,4,8 (0 = CNN output)")
    p.add_argument("--audio-name", default="wavlm", help="table name: audio_<name>_cond")
    p.add_argument("--video-name", default="resnet", help="table name: video_<name>_cond")
    p.add_argument("--out", default=None, help="output folder (default paths.features)")


args, cfg = setup(__doc__, extra)
emb = path(cfg, "emb")
out = path(cfg, "features") if args.out is None else __import__("pathlib").Path(args.out)
ids = np.load(emb / "clip_ids.npy", allow_pickle=True).astype(str)
full = assemble(load_index(cfg), load_features(cfg, "cond"), cfg, "cond")
if not np.array_equal(ids, full.clip_ids.astype(str)):
    raise SystemExit("embeddings do not match the current clip list; rerun scripts/12_dl_embed.py")

t0 = time.time()
A = np.load(emb / "audio.npy", mmap_mode="r")
layers = parse_layers(args.layers, A.shape[2])
Xa = pool_audio(A, np.load(emb / "audio_len.npy"), layers)
Xv = pool_video(np.load(emb / "video.npy", mmap_mode="r"), np.load(emb / "video_mask.npy"))
print(f"pooled audio {Xa.shape} (layers {layers.tolist()}), video {Xv.shape} in {time.time() - t0:.0f}s")

for kind, X, name, avail in (("audio", Xa, args.audio_name, full.mods["a"].avail),
                             ("video", Xv, args.video_name, full.mods["v"].avail)):
    has = ~np.isnan(X).any(1)
    # REPORT AVAILABILITY MISMATCHES, DO NOT HIDE THEM
    print(f"{kind}: {has.sum()} clips with a vector; available in the quality table: {avail.sum()}; "
          f"available but no vector: {(avail & ~has).sum()}; vector but unavailable: {(has & ~avail).sum()}")
    cols = [f"{name}_{j:04d}" for j in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    df.insert(0, "clip_id", ids)
    p = save_table(df, out / f"{kind}_{name}_cond")
    print(f"  wrote {p} ({p.stat().st_size / 1e6:.0f} MB)")
