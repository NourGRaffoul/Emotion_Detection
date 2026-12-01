r"""P4 model: pretrained encoders g_phi^m + cross-modal attention fusion head h_psi (MulT-style).

  audio : WavLM-Base+ / wav2vec 2.0-Base, learnable softmax-weighted average of all hidden
          layers (Pepino et al. 2021), optionally finetuning the top layers
  vision: ImageNet ResNet-50 applied per face crop
  fusion: [null] + tokens of each modality; each layer lets audio attend to vision and vision
          to audio; masked mean pooling; MLP -> K logits.

Modality dropout omega_m (P4) is implemented by masking every token of the dropped modality;
the always-present learned null token keeps attention well defined when a modality is absent.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AudioEncoder(nn.Module):
    def __init__(self, name: str, d_model: int, freeze: bool = True, unfreeze_top: int = 0):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        self.config = AutoConfig.from_pretrained(name)
        self.backbone = AutoModel.from_pretrained(name)
        n_layers = self.config.num_hidden_layers + 1
        self.layer_w = nn.Parameter(torch.zeros(n_layers))
        self.proj = nn.Sequential(nn.LayerNorm(self.config.hidden_size), nn.Linear(self.config.hidden_size, d_model))
        # NO ATTENTION MASK FOR GROUP-NORM EXTRACTORS (WAV2VEC2-BASE)
        self.use_mask = getattr(self.config, "feat_extract_norm", "layer") == "layer"
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
            if unfreeze_top > 0:
                for layer in self.backbone.encoder.layers[-unfreeze_top:]:
                    for p in layer.parameters():
                        p.requires_grad = True
        self.trainable_backbone = any(p.requires_grad for p in self.backbone.parameters())

    def forward(self, wav, wav_len):
        L = wav.shape[1]
        lens = wav_len.clamp(min=400)  # DUMMY LENGTH, MASKED LATER
        mask = (torch.arange(L, device=wav.device)[None] < lens[:, None]).long()
        kwargs = {"attention_mask": mask} if self.use_mask else {}
        with torch.set_grad_enabled(self.trainable_backbone and self.training):
            out = self.backbone(wav, output_hidden_states=True, **kwargs)
        hs = torch.stack(out.hidden_states, dim=0)  # (LAYERS, B, T, H)
        h = (F.softmax(self.layer_w, 0)[:, None, None, None] * hs).sum(0)
        T = h.shape[1]
        feat_len = self.backbone._get_feat_extract_output_lengths(lens).clamp(max=T)
        valid = torch.arange(T, device=wav.device)[None] < feat_len[:, None]
        return self.proj(h), valid & (wav_len > 0)[:, None]


class VisualEncoder(nn.Module):
    def __init__(self, name: str, d_model: int, freeze: bool = True):
        super().__init__()
        import torchvision.models as tvm
        if name == "resnet50":
            net, dim = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2), 2048
        elif name == "resnet18":
            net, dim = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1), 512
        else:
            raise ValueError(name)
        net.fc = nn.Identity()
        self.backbone = net
        self.frozen = freeze
        if freeze:
            for p in net.parameters():
                p.requires_grad = False
        self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d_model))

    def forward(self, frames):  # (B, T, 3, S, S)
        B, T = frames.shape[:2]
        with torch.set_grad_enabled(not self.frozen and self.training):
            f = self.backbone(frames.flatten(0, 1))
        return self.proj(f.view(B, T, -1))


class CrossModalBlock(nn.Module):
    """x attends to y (queries from x, keys/values from y), then a feed-forward layer."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ln_q, self.ln_kv, self.ln_ff = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, y, y_valid):
        kv = self.ln_kv(y)
        h, _ = self.attn(self.ln_q(x), kv, kv, key_padding_mask=~y_valid)
        x = x + self.drop(h)
        return x + self.drop(self.ff(self.ln_ff(x)))


def _masked_mean(x, valid):
    w = valid.float().unsqueeze(-1)
    return (x * w).sum(1) / w.sum(1).clamp(min=1.0)


class AVFusionModel(nn.Module):
    def __init__(self, cfg: dict, n_classes: int):
        super().__init__()
        c = cfg["dl"]
        d = c["d_model"]
        self.audio = AudioEncoder(c["audio_encoder"], d, c["freeze_audio_encoder"], c["unfreeze_top_layers"])
        self.vision = VisualEncoder(c["vision_encoder"], d, c["freeze_vision_encoder"])
        self.null_a = nn.Parameter(torch.zeros(1, 1, d))
        self.null_v = nn.Parameter(torch.zeros(1, 1, d))
        self.mod_emb = nn.Parameter(torch.zeros(2, d))
        self.pos_v = nn.Parameter(torch.zeros(1, cfg["features"]["video"]["n_frames"] + 1, d))
        self.a_from_v = nn.ModuleList([CrossModalBlock(d, c["n_heads"], c["dropout"]) for _ in range(c["n_fusion_layers"])])
        self.v_from_a = nn.ModuleList([CrossModalBlock(d, c["n_heads"], c["dropout"]) for _ in range(c["n_fusion_layers"])])
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(c["dropout"]), nn.Linear(2 * d, d), nn.GELU(),
                                  nn.Dropout(c["dropout"]), nn.Linear(d, n_classes))
        for p in (self.null_a, self.null_v, self.mod_emb, self.pos_v):
            nn.init.normal_(p, std=0.02)

    def train(self, mode: bool = True):
        """Frozen backbones stay in eval mode (keeps BatchNorm statistics fixed)."""
        super().train(mode)
        if not self.audio.trainable_backbone:
            self.audio.backbone.eval()
        if self.vision.frozen:
            self.vision.backbone.eval()
        return self

    def forward(self, batch, omega=None):
        A, a_valid = self.audio(batch["wav"], batch["wav_len"])
        V = self.vision(batch["frames"])
        v_valid = batch["frame_mask"].bool()
        a_valid = a_valid & batch["avail_a"][:, None]
        v_valid = v_valid & batch["avail_v"][:, None]
        if omega is not None:  # MODALITY DROPOUT
            a_valid = a_valid & omega[:, :1].bool()
            v_valid = v_valid & omega[:, 1:2].bool()
        B = A.shape[0]
        A = torch.cat([self.null_a.expand(B, -1, -1), A], 1) + self.mod_emb[0]
        V = torch.cat([self.null_v.expand(B, -1, -1), V], 1) + self.mod_emb[1] + self.pos_v[:, : V.shape[1] + 1]
        ones = torch.ones(B, 1, dtype=torch.bool, device=A.device)
        a_valid, v_valid = torch.cat([ones, a_valid], 1), torch.cat([ones, v_valid], 1)
        for fa, fv in zip(self.a_from_v, self.v_from_a):
            A, V = fa(A, V, v_valid), fv(V, A, a_valid)
        return self.head(torch.cat([_masked_mean(A, a_valid), _masked_mean(V, v_valid)], -1))


def sample_omega(avail_a, avail_v, p_a: float, p_v: float) -> torch.Tensor:
    """omega in {0,1}^2 per sample; a modality is only dropped if the other one is present."""
    B = avail_a.shape[0]
    da = (torch.rand(B, device=avail_a.device) < p_a) & avail_v
    dv = (torch.rand(B, device=avail_a.device) < p_v) & avail_a & ~da
    return torch.stack([~da, ~dv], 1).long()
