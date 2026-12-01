"""emocare: emotion recognition for dementia care.

Approach I (convex): P1 per-modality softmax/SVM -> P2 temperature scaling ->
P3 quality-aware, group-robust, Neyman-Pearson-constrained log-linear fusion.
Approach II (deep): P4 pretrained encoders + cross-modal attention fusion.
"""

__version__ = "0.1.0"

MODALITIES = ("a", "v")  # FIXED ORDER: AUDIO, VIDEO
