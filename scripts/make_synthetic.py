"""Write a synthetic CREMA-D-shaped dataset (index + feature/quality tables) so scripts 03-06 can
be exercised before real extraction finishes. Uses the real split/condition code.

Generative story: class prototypes in a few informative dimensions; older actors are less
expressive (age bias); corruption adds noise to the corresponding modality AND lowers its
quality indicators, so quality-aware fusion has something to learn.

    python scripts/make_synthetic.py --config configs/synthetic.yaml
    python scripts/03_p1_classifiers.py --config configs/synthetic.yaml   # etc.
"""
import numpy as np
import pandas as pd

from _common import setup

from emocare.config import path
from emocare.data.index import save_index
from emocare.data.splits import add_splits, assign_conditions, make_groups
from emocare.features.quality import AUDIO_Q, VIDEO_Q
from emocare.features.video import VIDEO_FEATURE_NAMES
from emocare.io import save_table
from emocare.labels import classes


def extra(p):
    p.add_argument("--clips-per-class", type=int, default=8)


args, cfg = setup(__doc__, extra)
rng = np.random.default_rng(cfg["seed"])
K, cl = len(classes(cfg)), classes(cfg)
n_act = 91
ages = np.clip(np.round(rng.gamma(2.0, 8.0, n_act) + 20), 20, 74).astype(int)
sexes = rng.choice(["Male", "Female"], n_act)
rows = []
for a in range(n_act):
    for k in range(K):
        for j in range(args.clips_per_class):
            cid = f"{1001 + a}_S{j:02d}_{cl[k][:3].upper()}_XX"
            rows.append(dict(clip_id=cid, actor=1001 + a, label=cl[k], age=ages[a], sex=sexes[a],
                             wav_path="", video_path="synthetic.flv"))
idx = add_splits(pd.DataFrame(rows), cfg)
idx = assign_conditions(idx, cfg)
idx["group"] = make_groups(idx, cfg["conditions"]["groups_by"])
save_index(idx, cfg)

N = len(idx)
y = np.array([cl.index(l) for l in idx["label"]])
expr = np.where(idx["age"].to_numpy() >= 50, 0.55, 1.0)  # AGE BIAS
act_off_a = {a: rng.normal(0, 0.5, 88) for a in idx["actor"].unique()}
act_off_v = {a: rng.normal(0, 0.5, 104) for a in idx["actor"].unique()}
mu_a = np.zeros((K, 88)); mu_a[:, :12] = rng.normal(0, 1.0, (K, 12))
mu_v = np.zeros((K, 104)); mu_v[:, :16] = rng.normal(0, 1.2, (K, 16))
offa = np.stack([act_off_a[a] for a in idx["actor"]])
offv = np.stack([act_off_v[a] for a in idx["actor"]])
Xa_clean = expr[:, None] * mu_a[y] + offa + rng.normal(0, 1.0, (N, 88))
Xv_clean = expr[:, None] * mu_v[y] + offv + rng.normal(0, 1.0, (N, 104))

cond = idx["condition"].to_numpy()
snr = idx["a_snr_db"].to_numpy(float)
sev_a = np.where(cond == "audio_noisy", np.clip((15 - np.nan_to_num(snr)) / 20, 0, 1), 0.0)
vsev = np.zeros(N)
for kind, (lo, hi) in (("blur", cfg["conditions"]["video"]["blur_sigma"]),
                       ("occlusion", cfg["conditions"]["video"]["occlusion_frac"]),
                       ("dark", cfg["conditions"]["video"]["dark_gamma"])):
    m = (cond == "video_degraded") & (idx["v_kind"].to_numpy() == kind)
    vsev[m] = (idx["v_severity"].to_numpy(float)[m] - lo) / (hi - lo)
Xa = Xa_clean + rng.normal(0, 1, (N, 88)) * (3.0 * sev_a)[:, None]
Xv = Xv_clean + rng.normal(0, 1, (N, 104)) * (3.0 * vsev)[:, None]


def q_noise(n, s=0.05):
    return rng.normal(0, s, n)


qa_clean = np.clip(np.stack([0.85 + q_noise(N), 0.8 + q_noise(N), 0.75 + q_noise(N)], 1), 0, 1)
qv_clean = np.clip(np.stack([1.0 - np.abs(q_noise(N, 0.03)), 0.8 + q_noise(N), 0.8 + q_noise(N), 0.95 + q_noise(N, 0.02)], 1), 0, 1)
qa = np.clip(qa_clean - np.stack([0.8 * sev_a, 0.5 * sev_a, 0.5 * sev_a], 1), 0, 1)
qv = np.clip(qv_clean - np.stack([0.4 * vsev, 0.7 * vsev, 0.4 * vsev, 0.5 * vsev], 1), 0, 1)
avail_a = (cond != "audio_missing").astype(int)
avail_v = (cond != "video_missing").astype(int)

fdir = path(cfg, "features")
aset = cfg["features"]["p1_audio_set"]
anames = [f"a{j:02d}" for j in range(88)]
for variant, A, V, QA, QV, aa, av in (("clean", Xa_clean, Xv_clean, qa_clean, qv_clean, np.ones(N, int), np.ones(N, int)),
                                      ("cond", Xa, Xv, qa, qv, avail_a, avail_v)):
    A, V = A.copy(), V.copy()
    A[aa == 0], V[av == 0] = np.nan, np.nan
    QA, QV = QA * aa[:, None], QV * av[:, None]
    save_table(pd.DataFrame(A, columns=anames).assign(clip_id=idx["clip_id"]), fdir / f"audio_{aset}_{variant}")
    save_table(pd.DataFrame(V, columns=VIDEO_FEATURE_NAMES).assign(clip_id=idx["clip_id"]), fdir / f"video_{variant}")
    q = pd.DataFrame({"clip_id": idx["clip_id"], "avail_a": aa, "avail_v": av,
                      **{k: QA[:, i] for i, k in enumerate(AUDIO_Q)}, **{k: QV[:, i] for i, k in enumerate(VIDEO_Q)},
                      "n_face": 8 * av, "error": ""})
    save_table(q, fdir / f"quality_{variant}")
print(f"synthetic data: {N} clips -> {fdir}")
print(idx.groupby(["split", "condition"]).size().unstack(fill_value=0))
