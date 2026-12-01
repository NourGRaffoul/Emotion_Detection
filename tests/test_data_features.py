import numpy as np
import pandas as pd
import pytest

from emocare.config import load_config
from emocare.data.corruptions import blur, mix_at_snr, occlude
from emocare.data.splits import add_splits, age_band, assign_conditions
from emocare.eval.metrics import ece, uar
from emocare.features.quality import audio_quality, video_quality


@pytest.fixture
def cfg():
    return load_config()


def fake_index(n_actors=40, per=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = [dict(clip_id=f"{a}_{j}", actor=a, age=int(rng.integers(20, 75)), sex=rng.choice(["Male", "Female"]),
                 label="anger", video_path="x.flv") for a in range(n_actors) for j in range(per)]
    return pd.DataFrame(rows)


def test_config_overrides_and_base():
    cfg = load_config(overrides=["p3.rho=0.9", "p3.alpha=null"])
    assert cfg["p3"]["rho"] == 0.9 and cfg["p3"]["alpha"] is None
    from emocare.config import PROJECT_ROOT
    syn = load_config(PROJECT_ROOT / "configs" / "synthetic.yaml")
    assert syn["paths"]["features"] == "data/synthetic/features" and syn["p3"]["rho"] == 0.5


def test_age_bands():
    assert list(age_band([20, 39, 40, 49, 50, 74], [40, 50])) == ["<40", "<40", "40-49", "40-49", ">=50", ">=50"]


def test_splits_are_speaker_independent_and_deterministic(cfg):
    a = assign_conditions(add_splits(fake_index(), cfg), cfg)
    b = assign_conditions(add_splits(fake_index(), cfg), cfg)
    pd.testing.assert_frame_equal(a, b)
    assert (a.groupby("actor")["split"].nunique() == 1).all()
    assert set(a["split"]) == {"train", "cal", "test"}
    assert ((a["condition"] == "audio_missing") == (a["avail_a"] == 0)).all()
    babble = a[(a["a_noise"] == "babble")]
    for _, r in babble.iterrows():  # OTHER ACTORS, SAME SPLIT
        others = a.set_index("clip_id").loc[r["babble_ids"].split(";")]
        assert (others["actor"] != r["actor"]).all() and (others["split"] == r["split"]).all()


def test_mix_at_snr():
    rng = np.random.default_rng(0)
    x = 0.1 * np.sin(np.arange(16000) / 10)
    n = rng.standard_normal(16000)
    y = mix_at_snr(x, n, 5.0)
    assert 10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2)) == pytest.approx(5.0, abs=0.05)


def test_audio_quality_drops_with_noise():
    sr = 16000
    t = np.arange(2 * sr) / sr
    env = (np.sin(2 * np.pi * 2 * t) > 0).astype(float)  # SPEECH-LIKE ENVELOPE
    clean = 0.3 * env * np.sign(np.sin(2 * np.pi * 150 * t))  # HARMONIC VOICED SOURCE
    noisy = mix_at_snr(clean, np.random.default_rng(0).standard_normal(len(t)), 0.0)
    qc, qn = audio_quality(clean, sr), audio_quality(noisy, sr)
    for k in ("snr_q", "tonality_q", "periodicity_q"):
        assert qc[k] > qn[k], (k, qc[k], qn[k])
        assert 0 <= qn[k] <= 1


def test_video_quality_blur_and_occlusion():
    rng = np.random.default_rng(0)
    img = (rng.uniform(0, 255, (112, 112)) * 0.5 + 64).astype(np.uint8)
    q_sharp = video_quality([img], 1)["sharp_q"]
    q_blur = video_quality([blur(img, 4.0)], 1)["sharp_q"]
    assert q_sharp > q_blur
    assert video_quality([], 8)["face_q"] == 0.0
    occ = occlude(np.full((100, 100, 3), 200, np.uint8), 0.5, (20, 20, 80, 80))
    assert (occ[50:80, 20:80] == 0).all() and (occ[20:49, 20:80] == 200).all()


def test_metrics():
    y = np.array([0, 0, 0, 1])
    assert uar(y, np.array([0, 0, 0, 0])) == 0.5
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.5, 1, 20000)
    yy = (rng.uniform(size=20000) < conf).astype(int)  # PERFECTLY CALIBRATED
    P = np.stack([1 - conf, conf], 1)
    assert ece(P, yy) < 0.02
    assert ece(np.stack([conf * 0, conf * 0 + 1], 1), yy) > 0.2


def test_texture_q_detects_occlusion_only():
    from emocare.features.quality import flat_block_fraction
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:112, 0:112]
    shading = 100 + 0.8 * yy + 30 * np.exp(-((xx - 56) ** 2) / 400)  # SHADED FACE
    face = np.clip(shading + rng.normal(0, 3, (112, 112)), 0, 255).astype(np.uint8)
    occluded = face.copy()
    occluded[56:, :] = 0  # BOTTOM HALF COVERED
    assert flat_block_fraction(face) == 0.0
    assert 0.3 < flat_block_fraction(occluded) < 0.6
    q_occ = video_quality([occluded], 1)["texture_q"]
    assert video_quality([face], 1)["texture_q"] == 1.0 and q_occ < 0.5
    assert video_quality([blur(face, 2.0)], 1)["texture_q"] > q_occ


def test_outer_folds_cover_every_actor_once(cfg):
    from emocare.data.splits import outer_folds
    idx = add_splits(fake_index(n_actors=45), cfg)
    f = outer_folds(idx, cfg, 5)
    test_role = f[f["role"] == "test"]
    assert test_role["actor"].is_unique and set(test_role["actor"]) == set(idx["actor"])  # TESTED ONCE
    assert (f.groupby("fold")["actor"].nunique() == 45).all()  # ALL ACTORS IN EVERY FOLD
    sizes = test_role.groupby("fold").size()
    assert sizes.max() - sizes.min() <= 2
    for k, fk in f.groupby("fold"):  # NO ACTOR IN TWO ROLES
        assert fk["actor"].is_unique and set(fk["role"]) == {"train", "cal", "test"}


# HYBRID: POOLED EMBEDDINGS
def test_pool_audio_and_video_masks():
    from emocare.deep.pooled import parse_layers, pool_audio, pool_video
    rng = np.random.default_rng(0)
    A = rng.standard_normal((5, 4, 3, 2)).astype(np.float16)
    lens = np.array([4, 2, 0, 1, 3])
    X = pool_audio(A, lens, layers=[0, 2], chunk=2)  # CHUNKING MUST NOT MATTER
    for i, n in enumerate(lens):
        if n == 0:
            assert np.isnan(X[i]).all()
        else:
            ref = A[i, :n][:, [0, 2]].astype(np.float32).mean(axis=(0, 1))
            np.testing.assert_allclose(X[i], ref, rtol=1e-5, atol=1e-6)
    V = rng.standard_normal((3, 4, 2)).astype(np.float16)
    M = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [0, 1, 1, 1]], bool)
    Y = pool_video(V, M)
    np.testing.assert_allclose(Y[0], V[0, :2].astype(np.float32).mean(0), rtol=1e-5)
    assert np.isnan(Y[1]).all()
    assert parse_layers("all", 13).tolist() == list(range(13))
    assert parse_layers("0-2,5", 13).tolist() == [0, 1, 2, 5]


def test_load_features_optional_video_set(tmp_path):
    import pandas as pd
    from emocare.convex.data import load_features
    from emocare.io import save_table
    ids = ["a", "b"]
    save_table(pd.DataFrame({"clip_id": ids, "x": [1.0, 2.0]}), tmp_path / "audio_wavlm_cond")
    save_table(pd.DataFrame({"clip_id": ids, "v": [0.0, 1.0]}), tmp_path / "video_cond")
    save_table(pd.DataFrame({"clip_id": ids, "r1": [5.0, 6.0], "r2": [7.0, 8.0]}), tmp_path / "video_resnet_cond")
    save_table(pd.DataFrame({"clip_id": ids}), tmp_path / "quality_cond")
    cfg = {"paths": {"features": str(tmp_path)}, "_root": str(tmp_path), "features": {"p1_audio_set": "wavlm"}}
    assert list(load_features(cfg, "cond")["v"].columns) == ["clip_id", "v"]  # DEFAULT: BLENDSHAPES
    cfg["features"]["p1_video_set"] = "resnet"
    assert list(load_features(cfg, "cond")["v"].columns) == ["clip_id", "r1", "r2"]
