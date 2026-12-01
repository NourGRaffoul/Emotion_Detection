"""P4 step 1 (GPU, e.g. Colab T4): frozen WavLM-Base+ / ResNet-50 embeddings for every clip.

Uses the assigned-condition inputs (same corrupted audio, same face crops as the convex pipeline)
and the same clips (failed extractions dropped). ~10-15 min on a T4.

    python scripts/12_dl_embed.py [--only audio|video]
Writes paths.emb (default data/emb): see emocare/deep/embed.py.
"""
import logging

from _common import setup

from emocare.config import path
from emocare.convex.data import assemble, load_features
from emocare.data.index import load_index

args, cfg = setup(__doc__, lambda p: p.add_argument("--only", choices=["audio", "video"], default=None))
import torch  # noqa: E402

from emocare.deep.embed import run_embedding  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type != "cuda":
    logging.warning("no GPU found: this will be slow (Colab: Runtime > Change runtime type > T4 GPU)")
full = assemble(load_index(cfg), load_features(cfg, "cond"), cfg, "cond")
print(f"{full.N} clips; audio available {full.mods['a'].avail.sum()}, video available {full.mods['v'].avail.sum()}")
which = (args.only,) if args.only else ("audio", "video")
run_embedding(full.meta, cfg, path(cfg, "cremad_root"), path(cfg, "crops") / "cond", path(cfg, "emb"), device, which)
print("embeddings written to", path(cfg, "emb"))
