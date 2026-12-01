"""P4: train the deep audio-visual model (same splits, same corrupted inputs as the convex pipeline).

    python scripts/07_train_dl.py                                   # defaults (frozen encoders)
    python scripts/07_train_dl.py --set dl.unfreeze_top_layers=2 --set dl.epochs=30
Exports results/dl/logits_{cal,test}.npz -> scripts/08_dl_evaluate.py
"""
from _common import results_dir, setup

from emocare.config import path
from emocare.convex.data import load_splits
from emocare.data.index import load_index
from emocare.deep.train import train_p4
from emocare.io import save_json
from emocare.labels import classes

args, cfg = setup(__doc__)
splits = load_splits(cfg, "cond")
index = load_index(cfg)
wav_lookup = dict(zip(index["clip_id"], index["wav_path"]))
out = results_dir(cfg, "dl")
history = train_p4(cfg, splits, path(cfg, "crops") / "cond", wav_lookup, out, len(classes(cfg)))
save_json(history, out / "history.json")
