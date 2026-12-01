"""Pack everything the Colab deep-learning notebook needs into ONE zip, laid out like the project,
so on Colab it is unzipped straight into the project folder (no GitHub download needed):

    data/interim/cremad_index.csv, data/interim/outer_folds.csv
    data/features/*            (final tables only, not the _parts checkpoints)
    data/crops/cond/*.npz      (face crops of the assigned-condition videos)
    data/raw/CREMA-D/AudioWAV/*.wav
    results/outer_cv/pooled_preds.npz   (convex predictions, for the paired comparison)

    python scripts/make_colab_bundle.py          -> colab_bundle.zip in the project folder (~2 GB)
Upload it, together with emocare.zip (the code), to MyDrive/emocare/.
"""
import os
import zipfile

from _common import ROOT, setup

from emocare.config import path

args, cfg = setup(__doc__)
items = []
interim = path(cfg, "interim")
for name in ("cremad_index.csv", "outer_folds.csv"):
    p = interim / name
    if not p.exists():
        raise SystemExit(f"missing {p}: run scripts 00 and 11 first")
    items.append(p)
items += [p for p in path(cfg, "features").iterdir() if p.is_file()]
crops = sorted((path(cfg, "crops") / "cond").glob("*.npz"))
wavs = sorted((path(cfg, "cremad_root") / "AudioWAV").glob("*.wav"))
if len(crops) < 1000 or len(wavs) < 7000:
    raise SystemExit(f"found {len(crops)} crops and {len(wavs)} wavs: expected ~6.7k and 7442")
items += crops + wavs
pooled = path(cfg, "results") / "outer_cv" / "pooled_preds.npz"
if pooled.exists():
    items.append(pooled)
else:
    print("note: results/outer_cv/pooled_preds.npz not found; the final comparison needs it")

out = ROOT / "colab_bundle.zip"
with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:  # NPZ/WAV BARELY COMPRESS
    for i, p in enumerate(items):
        zf.write(p, arcname=os.path.relpath(p, ROOT).replace(os.sep, "/"))
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(items)} files")
print(f"wrote {out} ({out.stat().st_size / 1e9:.2f} GB, {len(items)} files)")
