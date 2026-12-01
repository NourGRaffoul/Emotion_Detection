"""Extract audio (openSMILE), video (MediaPipe blendshapes) features, quality indicators, face crops.

    python scripts/01_extract_features.py --n-jobs 8                 # CREMA-D, clean + cond
    python scripts/01_extract_features.py --limit 40 --n-jobs 2      # quick check on 40 clips
    python scripts/01_extract_features.py --dataset elderreact       # ElderReact (clean only)

Resumable: progress is saved every --chunk-size clips; just rerun the same command after a
disconnect and finished chunks are skipped.
"""
from _common import setup

from emocare.config import path
from emocare.data.elderreact import build_elderreact_index
from emocare.data.index import load_index, save_index
from emocare.features.extract import run_extraction


def extra(p):
    p.add_argument("--dataset", choices=["cremad", "elderreact"], default="cremad")
    p.add_argument("--variants", nargs="+", default=None, help="default: clean cond (CREMA-D), clean (ElderReact)")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="only the first N clips (smoke test)")
    p.add_argument("--chunk-size", type=int, default=100,
                   help="clips per checkpoint; keep it fixed between a run and its resume")
    p.add_argument("--crops-archive", default=None,
                   help="folder (e.g. on Google Drive) receiving one tar of face crops per chunk")


args, cfg = setup(__doc__, extra)
if args.dataset == "cremad":
    index = load_index(cfg)
    variants = args.variants or ["clean", "cond"]
    prefix, crops_variant = "", "cond"
else:
    index = build_elderreact_index(path(cfg, "elderreact_root"), cfg["elderreact"]["emotions"],
                                   cfg["elderreact"]["label_threshold"])
    save_index(index, cfg, "elderreact")
    variants = args.variants or ["clean"]
    prefix, crops_variant = "elderreact_", "clean"
# BABBLE TALKERS CAN COME FROM ANY CLIP OF THE SPLIT
wav_lookup = dict(zip(index["clip_id"], index["wav_path"]))
if args.limit:
    index = index.head(args.limit)
    cfg["paths"]["features"] = str(path(cfg, "features")) + "_limit"
    print(f"--limit: writing to {cfg['paths']['features']}")
run_extraction(index, cfg, variants, args.n_jobs, prefix=prefix, crops_variant=crops_variant,
               chunk_size=args.chunk_size, crops_archive=args.crops_archive, wav_lookup=wav_lookup)
