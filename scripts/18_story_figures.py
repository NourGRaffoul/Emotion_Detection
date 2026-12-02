"""Summary ("big story") figures: scoreboard, effect forest, condition profile, alarm trade-off,
rho sweep, calibration, plus the single-split age x condition heatmap.

Drawn from the numbers reported in the result tables (sources below); if a run is redone, update the
numbers here. Usage:  python scripts/18_story_figures.py [OUT_DIR]   (default results/story)
Sources: outer_cv/pooled.md, outer_cv_hybrid_*/pooled.md, comparison/feature_sets.md,
comparison/roc_convex_vs_dl.md (AUROC CIs), dl_outer (bootstrap CIs and fold temperatures),
p1/p3/p3_results.json.
"""
import json
import os
import sys

import _common  # noqa: F401  (PUTS src/ ON sys.path, LIKE EVERY OTHER SCRIPT)
from emocare.eval import story

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/story"
os.makedirs(OUT, exist_ok=True)
H, D, W = "eGeMAPS + blendshapes", "WavLM + ResNet", "WavLM + blendshapes"

# 1. SCOREBOARD
groups = [
    (f"Hand-crafted features: {H}", [("product rule", "product rule"), ("P3", "P3")]),
    (f"Deep features: {D}", [("deep model (attention head)", "deep model"),
                    ("product rule ", "product rule"), ("P3 ", "P3")]),
    (f"Hybrid features: {W}", [("product rule  ", "product rule"), ("P3  ", "P3")]),
]
panels = {
    "UAR (all clips)": {
        "product rule": (0.6199, 0.598, 0.640), "P3": (0.5962, 0.577, 0.615),
        "deep model (attention head)": (0.6588, 0.637, 0.678),
        "product rule ": (0.6890, 0.669, 0.708), "P3 ": (0.6682, 0.647, 0.688),
        "product rule  ": (0.7235, 0.703, 0.742), "P3  ": (0.7170, 0.695, 0.736)},
    "Worst condition (accuracy)": {
        "product rule": (0.5206, 0.482, 0.552), "P3": (0.4575, 0.416, 0.498),
        "deep model (attention head)": (0.5053, 0.464, 0.549),
        "product rule ": (0.4385, 0.401, 0.478), "P3 ": (0.4225, 0.386, 0.459),
        "product rule  ": (0.5561, 0.512, 0.606), "P3  ": (0.5374, 0.495, 0.581)},
    "Worst age band (accuracy)": {
        "product rule": (0.5766, 0.528, 0.606), "P3": (0.5681, 0.513, 0.591),
        "deep model (attention head)": (0.6037, 0.545, 0.654),
        "product rule ": (0.6355, 0.576, 0.681), "P3 ": (0.6247, 0.556, 0.669),
        "product rule  ": (0.6904, 0.645, 0.721), "P3  ": (0.6850, 0.628, 0.717)},
    "Distress AUROC": {  # MEAN OF THE PER-FOLD AUROCS (comparison/roc_convex_vs_dl.md, feature_sets.md)
        "product rule": (0.8489, 0.833, 0.865), "P3": (0.8491, 0.833, 0.866),
        "deep model (attention head)": (0.8792, 0.862, 0.894),
        "product rule ": (0.8927, None, None), "P3 ": (0.8924, None, None),
        "product rule  ": (0.9128, None, None), "P3  ": (0.9118, None, None)},
}
story.scoreboard(groups, panels, f"{OUT}/story_scoreboard.png", ref="deep model (attention head)")

# 2. EFFECTS FOREST
sections = [
    ("The starting point", [("deep model − convex product rule (hand-crafted features)", 0.6588 - 0.6199, 0.019, 0.057)]),
    ("Features (convex chain fixed)", [
        ("WavLM instead of eGeMAPS: audio alone", 0.6196 - 0.4505, 0.155, 0.183),
        ("WavLM instead of eGeMAPS: fused (product rule)", 0.7235 - 0.6199, 0.093, 0.114),
        ("ResNet instead of blendshapes: video alone", 0.3836 - 0.4880, -0.127, -0.082)]),
    ("Fusion head (features fixed: WavLM + ResNet)", [
        ("attention head − convex product rule", 0.6588 - 0.6890, -0.045, -0.014),
        ("attention head − convex P3", 0.6588 - 0.6682, -0.024, 0.006)]),
    ("Group-robust fusion (P3 − product rule)", [
        (f"{H}", 0.5962 - 0.6199, -0.034, -0.014),
        (f"{W}", 0.7170 - 0.7235, -0.014, -0.000),
        (f"{D}", 0.6682 - 0.6890, -0.029, -0.012)]),
    ("Net result", [("deep model − best hybrid (WavLM + blendshapes, product rule)", 0.6588 - 0.7235, -0.080, -0.049)]),
]
story.forest(sections, f"{OUT}/story_effects.png")

# 3. CONDITION PROFILE
conds = ["clean", "video_degraded", "audio_noisy", "video_missing", "audio_missing"]
acc = {
    H: dict(zip(["audio_missing", "audio_noisy", "clean", "video_degraded", "video_missing"],
                [0.5561, 0.6060, 0.6710, 0.6151, 0.5206])),
    W: dict(zip(["audio_missing", "audio_noisy", "clean", "video_degraded", "video_missing"],
                [0.5561, 0.6385, 0.7856, 0.7590, 0.7358])),
    D: dict(zip(["audio_missing", "audio_noisy", "clean", "video_degraded", "video_missing"],
                [0.4385, 0.5841, 0.7737, 0.7251, 0.7358])),
    "deep model": dict(zip(["audio_missing", "audio_noisy", "clean", "video_degraded", "video_missing"],
                           [0.5053, 0.5887, 0.7322, 0.6551, 0.6546])),
}
story.condition_profile({f"{k} (product rule)" if k != "deep model" else "deep model (WavLM + ResNet)": v
                         for k, v in acc.items()}, conds, f"{OUT}/story_conditions.png")

# 4. ALARM TRADE-OFF
story.alarm_tradeoff({
    H: ((0.2422, 0.2285), (0.0829, 0.4819), 0.849),
    D: ((0.1959, 0.1905), (0.0940, 0.3421), 0.893),
    "deep model": ((0.2257, 0.1800), (0.1116, 0.3513), 0.879),
    W: ((0.1821, 0.1653), (0.0973, 0.2831), 0.913),
}, f"{OUT}/story_alarm.png")

# 5. RHO SWEEP
story.rho_sweep({
    "UAR": {H: [0.6119, 0.5962, 0.5826], D: [0.6843, 0.6682, 0.6543], W: [0.7236, 0.7170, 0.7040]},
    "Worst condition (accuracy)": {H: [0.5013, 0.4575, 0.4420], D: [0.4291, 0.4225, 0.3877],
                                   W: [0.5361, 0.5374, 0.5107]},
}, [0, 0.5, 1], f"{OUT}/story_rho.png")

# 6. CALIBRATION
story.calibration_dumbbell({
    "eGeMAPS audio (convex)": (0.0399, 0.0407, 1.164),
    "blendshape video (convex)": (0.0410, 0.0494, 1.224),
    "WavLM audio (convex)": (0.0342, 0.0370, 1.060),
    "ResNet video (convex)": (0.1194, 0.0581, 1.706),
    "deep model (fused)": (0.1645, 0.0374, 1.924),
}, f"{OUT}/story_calibration.png")
print("done")

# 7. SINGLE-SPLIT HEATMAP (NEEDS SCRIPT 05)
p3 = "results/p1/p3/p3_results.json"
if os.path.exists(p3):
    with open(p3) as f:
        story.group_heatmap(json.load(f), ["product rule", "P3"], f"{OUT}/story_group_heatmap.png")
print("figures written to", OUT)

# 8. R4 REVERSE TRANSFER
# SOURCE: results/r4/elderreact_to_cremad.md
story.age_transfer({
    "trained on ElderReact (older adults, spontaneous)": {
        "Mean AUC, 5 shared emotions": [(0.675, 0.659, 0.690), (0.637, 0.610, 0.668), (0.687, 0.659, 0.717)],
        "Distress AUC": [(0.627, 0.598, 0.657), (0.591, 0.534, 0.649), (0.600, 0.556, 0.654)]},
    "trained on CREMA-D (actors, outer CV)": {
        "Mean AUC, 5 shared emotions": [(0.923, 0.907, 0.939), (0.903, 0.874, 0.938), (0.888, 0.861, 0.916)],
        "Distress AUC": [(0.890, 0.867, 0.913), (0.870, 0.824, 0.915), (0.867, 0.816, 0.911)]},
}, ["<40", "40-49", ">=50"], f"{OUT}/story_age_transfer.png")
print("age-transfer figure written")

# 9. GENERALISATION IN BOTH DIRECTIONS
# SOURCES: results/r4/r4.md (CREMA-D MODEL ON ELDERREACT), results/r4/elderreact_to_cremad.md
# (ELDERREACT MODEL: SANITY LINE = IN-DOMAIN; CLEAN-CONDITION TABLE = BOTH MODELS ON CREMA-D)
ROWS = ["anger", "disgust", "fear", "happiness", "sadness", "mean (5 emotions)"]
ER_IN = {"anger": 0.576, "disgust": 0.633, "fear": 0.611, "happiness": 0.766, "sadness": 0.677}
CD_ON_ER = {"anger": 0.5217, "disgust": 0.5577, "fear": 0.5695, "happiness": 0.6595, "sadness": 0.6014}
CD_IN = {"anger": 0.943, "disgust": 0.912, "fear": 0.855, "happiness": 0.970, "sadness": 0.883}
ER_ON_CD = {"anger": 0.544, "disgust": 0.595, "fear": 0.647, "happiness": 0.899, "sadness": 0.665}
for d in (ER_IN, CD_ON_ER, CD_IN, ER_ON_CD):
    d["mean (5 emotions)"] = sum(d[e] for e in ROWS[:5]) / 5
ROWS.append("distress")
ER_IN["distress"], CD_ON_ER["distress"], CD_IN["distress"], ER_ON_CD["distress"] = 0.668, 0.5142, 0.881, 0.616
story.transfer_comparison({
    "Tested on ElderReact": {"in": ("trained on ElderReact", 0, ER_IN), "out": ("trained on CREMA-D", 1, CD_ON_ER)},
    "Tested on CREMA-D": {"in": ("trained on CREMA-D", 1, CD_IN), "out": ("trained on ElderReact", 0, ER_ON_CD)},
}, ROWS, f"{OUT}/story_generalisation.png")
print("generalisation figure written")
