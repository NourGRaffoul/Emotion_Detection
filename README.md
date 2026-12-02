# emocare

Emotion recognition for dementia care: comparison of a convex pipeline vs. a deep model.

- **Convex:** P1 ridge softmax per modality → P2 temperature scaling → P3 quality-aware,
  group-robust fusion with a false-alarm constraint (cvxpy).
- **Deep:** frozen WavLM + ResNet-50 embeddings with a cross-modal attention head.
- **Data:** CREMA-D (91 actors, simulated noise and missing modalities) and ElderReact (older adults).

## Setup

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -e ".[all]"
pytest -q
```

Data are not included. Place CREMA-D in `data/raw/CREMA-D/` and ElderReact in `data/raw/ElderReact/`
(available from the authors on request). Paths and settings: `configs/default.yaml`.

## Pipeline

| Step | Script |
|---|---|
| Index, features | `00_build_index`, `01_extract_features` |
| P1, P2, P3 (single split) | `03`, `04`, `05` |
| Convex, 5-fold actor CV | `11_outer_cv` |
| Deep model (Colab, `colab_dl.ipynb`) | `12_dl_embed`, `13_dl_outer_cv`, `14_compare_outer` |
| Convex on deep features | `16_export_emb_features`, `11_outer_cv --tag`, `17_compare_features` |
| R1 eGeMAPS, R3 group DRO | `02`, `06` |
| R4 ElderReact, both directions | `10_r4_elderreact`, `19_elderreact_to_cremad` |
| Figures | `15_roc_compare`, `18_story_figures` |

Results go to `results/`. `07_train_dl`, `08_dl_evaluate`, `09_compare` (single-split deep model) are
kept for reference only and are not expected to run with the current config.

## Colab inputs and where they come from

| Notebook needs | Created by |
|---|---|
| `MyDrive/emocare/emocare.zip` (both notebooks) | no script: zip the repository by hand |
| `interim/cremad_index.csv` | `00_build_index` (`colab_extract`, section 3) |
| `features/*`, `features_limit/*` (`.parquet`, or `.csv.gz` without pyarrow) | `01_extract_features` |
| `crops/*.tar` | `01_extract_features --crops-archive` |
| `colab_bundle.zip` (`colab_dl`) | `make_colab_bundle`, run locally once `00`, `01`, `11` are done and the crop tars are unpacked into `data/crops/` |
| `results/outer_cv/pooled_preds.npz`, `data/interim/outer_folds.csv` (inside the bundle) | `11_outer_cv` |
| `data/emb/*` | `12_dl_embed` (`colab_dl`, section 2) |
| `features_hybrid/*_cond.parquet` | `16_export_emb_features`; copy them into the local `data/features/` before `11_outer_cv --tag hybrid_*` |

## Notes on results

**ElderReact (R4).** The CREMA-D-trained convex pipeline transfers poorly to ElderReact (distress AUC
0.51 product rule, 0.50 P3; per-emotion AUC 0.52–0.66, `results/r4/r4.md`). Read this against how hard
ElderReact is in-domain:

- models trained and tested on ElderReact itself reach only 0.60–0.64 mean AUC (`r4.md`, part (a)), and
  the reverse-direction model reaches 0.67 distress AUC in-domain (`results/r4/elderreact_to_cremad.md`);
- ElderReact is multi-label (several emotions can be present in one clip, binarised at
  `elderreact.label_threshold`), while CREMA-D has one acted label per clip plus neutral, so "distress
  present" is not the same target in the two datasets;
- spontaneous reactions of older adults vs. acted portrayals by 20–74-year-old actors.

`results/story/story_generalisation.png` shows the share of in-domain above-chance AUC kept in each direction.
