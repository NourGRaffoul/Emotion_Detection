"""Index CREMA-D, assign speaker-independent splits and simulated acquisition conditions.

    python scripts/00_build_index.py [--config configs/default.yaml]
Writes data/interim/cremad_index.csv (one row per clip; deterministic given `seed`).
"""
from _common import setup

from emocare.config import path
from emocare.data.cremad import build_cremad_index
from emocare.data.index import save_index
from emocare.data.splits import add_splits, assign_conditions, make_groups

args, cfg = setup(__doc__)
idx = build_cremad_index(path(cfg, "cremad_root"), cfg["cremad"]["exclude_clips"], cfg["cremad"]["use_perceived_labels"])
idx = add_splits(idx, cfg)
idx = assign_conditions(idx, cfg)
idx["group"] = make_groups(idx, cfg["conditions"]["groups_by"])
p = save_index(idx, cfg)
print(f"wrote {p}")
print(idx.groupby(["split", "condition"]).size().unstack(fill_value=0))
print("\nclips per group and split:")
print(idx.groupby(["group", "split"]).size().unstack(fill_value=0))
