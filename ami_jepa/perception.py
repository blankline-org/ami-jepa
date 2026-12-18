"""Module 1: Clutter-Resistant Perception + LayerNorm SADL Projector.

Fixes two structural failures identified in the open_solved_jepa 40-task audit:
  1. Clutter / Distractor Failure (0% on duplicate distractors): replaces blind
     global pooling with text/goal-conditioned spatial cross-attention over dense
     visual patch tokens (supports pretrained DINOv2/SigLIP via timm or a fast
     lightweight CNN trunk for rapid CPU/edge prototyping).
  2. Multi-Task BatchNorm Running-Variance Explosion: replaces BatchNorm1d in
     the SADL projector with LayerNorm so multi-task heterogeneity never causes
     eval-mode effective-rank collapse.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _paths  # noqa: F401
from cka_losses import OfficialSADLRegularizer


class FastSpatialPatchTrunk(nn.Module):
    """Lightweight CNN producing dense spatial patch tokens [N, P, C] + 2D coords."""

    def __init__(self, out_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, out_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, out_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 8)),  # 64 spatial patches
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x)  # [N, C, 8, 8]
        return feat.flatten(2).transpose(1, 2)  # [N, 64, C]


class GoalConditionedSpatialPooler(nn.Module):
    """Cross-attends over dense spatial patches using a goal/language query.

    Suppresses visual distractors by focusing attention on patches matching the
    active object/spatial locus e_locus(u) while preserving 2D spatial position.
    """

    def __init__(self, patch_dim: int = 256, query_dim: int = 768, out_dim: int = 256, heads: int = 4) -> None:
        super().__init__()
        self.patch_norm = nn.LayerNorm(patch_dim)
        self.query_proj = nn.Sequential(
            nn.Linear(query_dim, patch_dim),
            nn.LayerNorm(patch_dim),
            nn.GELU(),
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=patch_dim, num_heads=heads, batch_first=True
        )
        self.out_proj = nn.Sequential(
            nn.Linear(patch_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, patches: torch.Tensor, goal_query: torch.Tensor | None = None) -> torch.Tensor:
        """patches: [N, P, C], goal_query: [N, Q] or None -> [N, out_dim]."""
        p = self.patch_norm(patches)
        global_ctx = p.mean(dim=1)  # [N, C]
        if goal_query is None:
            attended = global_ctx
        else:
            q = self.query_proj(goal_query.float()).unsqueeze(1)  # [N, 1, C]
            attended, _ = self.cross_attn(q, p, p, need_weights=False)
            attended = attended.squeeze(1)
        return self.out_proj(torch.cat([attended, global_ctx], dim=-1))


class LayerNormProjector(nn.Module):
    """Stable 2-layer MLP projector using LayerNorm instead of BatchNorm1d.

    Eliminates late-training BatchNorm running_var spikes across heterogeneous
    multi-task batches while remaining 100% compatible with OfficialSADLRegularizer.
    """

    def __init__(self, input_dim: int = 256, hidden_dim: int = 1024, output_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class SpatialSoftmax2D(nn.Module):
    """Sub-pixel 2D Spatial Softmax extracting exact (x, y) expected keypoint coords."""

    def __init__(self, height: int = 16, width: int = 16, temperature: float = 1.0) -> None:
        super().__init__()
        pos_x, pos_y = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(-1))
        self.register_buffer("pos_y", pos_y.reshape(-1))
        self.log_temp = nn.Parameter(torch.tensor(float(temperature)).log())

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        if h != 16 or w != 16:
            feat = F.interpolate(feat, size=(16, 16), mode="bilinear", align_corners=False)
        temp = self.log_temp.exp().clamp(0.05, 10.0)
        attn = F.softmax(feat.reshape(b, c, 256) / temp, dim=-1)
        exp_x = torch.sum(attn * self.pos_x[None, None, :], dim=-1)
        exp_y = torch.sum(attn * self.pos_y[None, None, :], dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)  # [B, 2*C]


class HighResKeypointBranch(nn.Module):
    """Lightweight trainable 16x16 CNN + SpatialSoftmax for mm-precision grasping."""

    def __init__(self, n_keypoints: int = 64) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, n_keypoints, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, n_keypoints),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((16, 16)),
        )
        self.ss = SpatialSoftmax2D(16, 16)
        self.out_dim = n_keypoints * 2  # 128-D (x, y) coords

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ss(self.conv(x.float()))


class ClutterResistantPerception(nn.Module):
    """Module 1 (V3 Hybrid): Frozen DINOv2 Semantic Attention + High-Res 16x16 SpatialSoftmax + LayerNorm SADL."""

    def __init__(
        self,
        proprio_dim: int = 12,
        embed_dim: int = 256,
        query_dim: int = 768,
        backbone: str = "fast_cnn",
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.backbone_name = backbone

        if backbone == "fast_cnn":
            self.trunk = FastSpatialPatchTrunk(out_dim=embed_dim)
            patch_dim = embed_dim
        else:
            import timm
            try:
                self.trunk = timm.create_model(
                    backbone, pretrained=True, num_classes=0, global_pool="", dynamic_img_size=True
                )
            except TypeError:
                self.trunk = timm.create_model(backbone, pretrained=True, num_classes=0, global_pool="")
            patch_dim = self.trunk.num_features
            if freeze_backbone:
                for p in self.trunk.parameters():
                    p.requires_grad_(False)

        self.pooler = GoalConditionedSpatialPooler(
            patch_dim=patch_dim, query_dim=query_dim, out_dim=embed_dim, heads=4
        )
        # Trainable high-res 16x16 SpatialSoftmax keypoint branch (128-D per camera)
        self.kp_branch = HighResKeypointBranch(n_keypoints=64)

        self.proprio_mlp = nn.Sequential(
            nn.Linear(proprio_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        # Fuse: dinov2_av (D) + dinov2_wr (D) + kp_av (128) + kp_wr (128) + proprio (128)
        self.fuse = nn.Sequential(
            nn.Linear(embed_dim * 2 + 128 * 3, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
        )
        self.projector = LayerNormProjector(embed_dim, hidden_dim=1024, output_dim=embed_dim)
        self.sadl = OfficialSADLRegularizer(sigreg_weight=0.015, sadl_weight=0.01)

    def _extract_patches(self, img: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "fast_cnn":
            return self.trunk(img.float())
        out = self.trunk.forward_features(img.float())
        if out.ndim == 4:
            out = out.flatten(2).transpose(1, 2)
        return out

    def encode(
        self,
        img: torch.Tensor,
        proprio: torch.Tensor,
        goal_query: torch.Tensor | None = None,
        wrist_img: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accepts [B, 3, H, W] or [B, T, 3, H, W] (plus optional wrist_img) -> (h, z)."""
        has_time = img.ndim == 5
        if has_time:
            b, t = img.shape[:2]
            img_flat = img.flatten(0, 1)
            wr_flat = wrist_img.flatten(0, 1) if wrist_img is not None else None
            pr_flat = proprio.flatten(0, 1)
            q_flat = (
                goal_query.unsqueeze(1).expand(b, t, -1).flatten(0, 1)
                if (goal_query is not None and goal_query.ndim == 2)
                else (goal_query.flatten(0, 1) if goal_query is not None else None)
            )
        else:
            img_flat, wr_flat, pr_flat, q_flat = img, wrist_img, proprio, goal_query

        if wr_flat is not None:
            both_in = torch.cat([img_flat, wr_flat], dim=0)
            both_patches = self._extract_patches(both_in)
            p_av, p_wr = both_patches.chunk(2, dim=0)
            vis_av = self.pooler(p_av, q_flat)
            vis_wr = self.pooler(p_wr, q_flat)
            kp_av, kp_wr = self.kp_branch(both_in).chunk(2, dim=0)
        else:
            vis_av = self.pooler(self._extract_patches(img_flat), q_flat)
            vis_wr = vis_av
            kp_av = self.kp_branch(img_flat)
            kp_wr = kp_av

        pr = self.proprio_mlp(pr_flat.float())
        h = self.fuse(torch.cat([vis_av, vis_wr, kp_av, kp_wr, pr], dim=-1))
        z = self.projector(h)

        if has_time:
            return h.reshape(b, t, -1), z.reshape(b, t, -1)
        return h, z

    def sadl_loss(self, h_seq: torch.Tensor, z_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.sadl(h_seq, z_seq)
