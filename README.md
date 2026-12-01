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

Results go to `results/`. `make_synthetic.py` builds a small synthetic set for smoke tests.
