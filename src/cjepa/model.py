"""Object-Centric Slot Encoder, Causal-JEPA (C-JEPA), Patch-Token JEPA, and SIGReg.

Implements the core architecture for Causal-JEPA (arXiv:2602.11389):
  - `sigreg_loss`: Epps-Pulley Sketched Isotropic Gaussian Regularization.
  - `ObjectSlotEncoder`: Lightweight spatial-softmax Slot Attention CNN extracting
    K=4 compact object tokens (+ presence scores) from 32x32 RGB frames.
  - `CausalJEPAPredictor`: Spatio-temporal Relational Transformer predictor supporting
    object-level latent masking (`context_mask`) and physical object-removal
    interventions (`active_obj_mask`), plus object-to-object attention extraction.
  - `PatchTokenEncoder` & `PatchTokenPredictor`: 64-token (8x8 patch grid) JEPA
    baseline for benchmarking token efficiency and MPC planning speed.
  - `LinearSlotPositionProbe`: Frozen-latent linear probe for physical coordinate evaluation.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cjepa.env import BG_COLOR, NUM_OBJECTS, OBJECT_COLORS


def sigreg_loss(
    z: torch.Tensor,
    num_slices: int = 32,
    num_knots: int = 17,
    t_max: float = 3.0,
    max_samples: int = 512,
) -> torch.Tensor:
    """Epps-Pulley Sketched Isotropic Gaussian Regularization (SIGReg).

    Penalizes deviation of random 1D projections of latent embeddings `z` from a
    standard normal N(0, 1) distribution via characteristic-function matching,
    preventing representation collapse without negative pairs.
    """
    x = z.reshape(-1, z.shape[-1])
    n, d = x.shape
    if n < 4:
        return x.new_tensor(0.0)
    if n > max_samples:
        idx = torch.randperm(n, device=x.device)[:max_samples]
        x = x[idx]
        n = max_samples

    # Random unit projection directions (D, M)
    dirs = torch.randn(d, num_slices, device=x.device, dtype=x.dtype)
    dirs = F.normalize(dirs, dim=0)
    proj = x @ dirs  # (N, M)

    # Quadrature knots on [-t_max, t_max] with Gaussian weight exp(-t^2 / 2)
    t = torch.linspace(-t_max, t_max, num_knots, device=x.device, dtype=x.dtype)
    dt = (2.0 * t_max) / float(num_knots - 1)
    weights = torch.exp(-0.5 * t * t) * dt  # (Q,)
    target_cf = torch.exp(-0.5 * t * t)  # real CF of N(0, 1), imaginary part is 0

    # Empirical characteristic function: mean_i exp(i * t * proj_{i,m})
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)  # (N, M, Q)
    emp_cos = torch.cos(angles).mean(dim=0)  # (M, Q)
    emp_sin = torch.sin(angles).mean(dim=0)  # (M, Q)

    diff_sq = (emp_cos - target_cf.unsqueeze(0)).pow(2) + emp_sin.pow(2)  # (M, Q)
    ep_stat = (diff_sq * weights.unsqueeze(0)).sum(dim=-1).mean()
    return ep_stat


class ObjectSlotEncoder(nn.Module):
    """Unsupervised object-centric slot encoder mapping 32x32 RGB -> K=4 object tokens.

    Combines color-keyed iterative Spatial-Softmax Slot Attention (K=4 object slots +
    1 dedicated background slot) with an appearance-invariant CoordConv shape branch so
    that pairwise latent slot differences `s_j - s_i` preserve Euclidean inter-object
    geometry across all object pairs while cleanly detecting absent/removed objects.
    """

    def __init__(
        self,
        num_objects: int = NUM_OBJECTS,
        slot_dim: int = 8,
        feat_dim: int = 16,
        img_size: int = 32,
    ) -> None:
        super().__init__()
        self.num_objects = num_objects
        self.num_slots = num_objects + 1  # K objects + 1 background slot
        self.slot_dim = slot_dim
        self.feat_dim = feat_dim
        self.img_size = img_size
        self.grid_size = img_size // 2  # 16x16 spatial feature grid
        self.dec_grid_size = img_size // 4  # 8x8 fast spatial broadcast grid

        # Appearance-invariant CoordConv shape backbone: [luminance, x, y] -> (16, 16, 16)
        self.conv1 = nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(12, feat_dim, kernel_size=3, stride=1, padding=1)

        # Learnable RGB prototypes refined end-to-end purely from unsupervised RGB reconstruction
        init_protos = torch.cat(
            [
                torch.tensor(OBJECT_COLORS, dtype=torch.float32),
                torch.tensor(BG_COLOR, dtype=torch.float32).unsqueeze(0),
            ],
            dim=0,
        )  # (5, 3)
        self.color_protos = nn.Parameter(init_protos)
        self.log_color_temp = nn.Parameter(torch.tensor(math.log(20.0)))

        # Lightweight Slot Attention refinement over 16x16 spatial tokens
        self.slot_queries = nn.Parameter(torch.randn(self.num_slots, feat_dim) * 0.08)
        self.to_k = nn.Linear(feat_dim, feat_dim, bias=False)
        self.to_v = nn.Linear(feat_dim, feat_dim, bias=False)
        self.to_q = nn.Linear(feat_dim, feat_dim, bias=False)

        # Shared linear slot projection preserving inter-object metric structure
        self.slot_linear = nn.Linear(feat_dim + 3, slot_dim)

        # Fast 8x8 spatial broadcast decoder (used ONLY during unsupervised RGB pretraining)
        self.bg_color_head = nn.Parameter(torch.tensor(BG_COLOR, dtype=torch.float32))
        self.obj_color_head = nn.Parameter(torch.tensor(OBJECT_COLORS, dtype=torch.float32))
        self.slot_dec = nn.Sequential(
            nn.Linear(slot_dim + 2, 16),
            nn.GELU(),
            nn.Linear(16, 1),  # per-slot alpha logit
        )

        # Register normalized coordinate grids (32x32, 16x16, and 8x8)
        c32 = (torch.arange(img_size, dtype=torch.float32) + 0.5) / float(img_size)
        gy32, gx32 = torch.meshgrid(c32, c32, indexing="ij")
        self.register_buffer("grid32", torch.stack([gx32, gy32], dim=0))

        c16 = (torch.arange(self.grid_size, dtype=torch.float32) + 0.5) / float(self.grid_size)
        gy16, gx16 = torch.meshgrid(c16, c16, indexing="ij")
        self.register_buffer("grid16", torch.stack([gx16, gy16], dim=0))

        c8 = (torch.arange(self.dec_grid_size, dtype=torch.float32) + 0.5) / float(
            self.dec_grid_size
        )
        gy8, gx8 = torch.meshgrid(c8, c8, indexing="ij")
        self.register_buffer("grid8", torch.stack([gx8, gy8], dim=0))

    def encode_with_details(
        self, frames: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode RGB frames `(B, 3, 32, 32)` -> `(slots, presence, masks)`."""
        bsz = frames.shape[0]
        lum = frames.mean(dim=1, keepdim=True)  # (B, 1, 32, 32)
        g32 = self.grid32.unsqueeze(0).expand(bsz, -1, -1, -1)
        h = F.gelu(self.conv1(torch.cat([lum, g32], dim=1)))
        h = F.gelu(self.conv2(h))  # (B, D, 16, 16)
        feats = h.permute(0, 2, 3, 1).reshape(bsz, -1, self.feat_dim)  # (B, 256, D)

        # Color-keyed competitive slot affinity on downsampled 16x16 RGB
        rgb16 = F.avg_pool2d(frames, kernel_size=2, stride=2)
        rgb_flat = rgb16.permute(0, 2, 3, 1).reshape(bsz, -1, 3)
        color_dist = (rgb_flat.unsqueeze(2) - self.color_protos.view(1, 1, self.num_slots, 3)).pow(
            2
        ).sum(dim=-1)  # (B, 256, S)
        color_temp = torch.exp(self.log_color_temp).clamp(4.0, 45.0)
        color_logits = (-color_temp * color_dist).transpose(1, 2)  # (B, S, 256)

        # Slot Attention step refining competitive masks
        keys = self.to_k(feats)
        vals = self.to_v(feats)
        q = self.to_q(self.slot_queries.unsqueeze(0).expand(bsz, -1, -1))
        dot_logits = torch.bmm(q, keys.transpose(1, 2)) / math.sqrt(float(self.feat_dim))
        attn_masks = F.softmax(0.15 * dot_logits + color_logits, dim=1)  # (B, S, 256)

        obj_masks = attn_masks[:, : self.num_objects, :]  # (B, K, 256)
        mass = obj_masks.sum(dim=-1)  # (B, K)
        presence = torch.sigmoid((mass - 1.2) * 2.5)  # (B, K) in [0, 1]

        norm_obj = obj_masks / (mass.unsqueeze(-1) + 1e-4)
        g16_flat = self.grid16.reshape(2, -1).transpose(0, 1).unsqueeze(0).expand(bsz, -1, -1)
        centroids = torch.bmm(norm_obj, g16_flat)  # (B, K, 2)
        pooled_feat = torch.bmm(norm_obj, vals) * 0.08  # (B, K, D)

        gate = presence.unsqueeze(-1)
        centered_xy = (centroids - 0.5) * 3.0
        slot_in = torch.cat([pooled_feat * gate, centered_xy * gate, gate], dim=-1)
        slots = self.slot_linear(slot_in)
        masks_2d = attn_masks.reshape(bsz, self.num_slots, self.grid_size, self.grid_size)
        return slots, presence, masks_2d

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode `(B, 3, 32, 32)` RGB frames into `(B, K, slot_dim)` object tokens."""
        slots, _, _ = self.encode_with_details(frames)
        return slots

    def decode(self, slots: torch.Tensor) -> torch.Tensor:
        """Fast 8x8 spatial broadcast slot decoder upsampled to 32x32 RGB."""
        bsz, k, d = slots.shape
        g8 = self.grid8.permute(1, 2, 0).reshape(1, 1, -1, 2).expand(bsz, k, -1, -1)
        s_exp = slots.unsqueeze(2).expand(bsz, k, g8.shape[2], d)
        alpha_logits = self.slot_dec(torch.cat([s_exp, g8], dim=-1))  # (B, K, 64, 1)

        bg_logit = torch.zeros(bsz, 1, g8.shape[2], 1, device=slots.device, dtype=slots.dtype)
        weights = F.softmax(torch.cat([alpha_logits, bg_logit], dim=1), dim=1)  # (B, K+1, 64, 1)
        palette = torch.cat(
            [self.obj_color_head.clamp(0.0, 1.0), self.bg_color_head.clamp(0.0, 1.0).unsqueeze(0)],
            dim=0,
        ).view(1, self.num_slots, 1, 3)
        recon8 = (weights * palette).sum(dim=1).permute(0, 2, 1).reshape(
            bsz, 3, self.dec_grid_size, self.dec_grid_size
        )
        return F.interpolate(recon8, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)


class RelationalTransformerLayer(nn.Module):
    """Pre-LN Transformer layer exposing attention weights for causal interaction analysis."""

    def __init__(self, d_model: int, n_heads: int, dim_feedforward: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.norm1(x)
        attn_out, attn_weights = self.attn(
            h,
            h,
            h,
            key_padding_mask=key_padding_mask,
            need_weights=return_attn,
            average_attn_weights=True,
        )
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x, attn_weights


class RelationalEdgeAttentionLayer(nn.Module):
    """Independent-Causal-Mechanism (ICM) Distance-Aware Relational Attention over K=4 slots.

    Computes pairwise cross-object interactions with independent sigmoid gates multiplied
    by a learned per-head latent radial contact gate `sigmoid(sharp * (radius - d_ij))`
    (masked strictly to 0 when `j == i` or when object `j` is removed via
    `active_obj_mask[j] == False`). Distant distractors naturally gate to zero,
    preventing softmax renormalization drift under counterfactual object removal.
    """

    def __init__(self, d_model: int, n_heads: int, dim_feedforward: int, slot_dim: int = 8) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.self_net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.self_gate_logit = nn.Linear(d_model, n_heads)

        # Learned per-head radial contact kernel in latent slot space (zero privileged coords)
        self.slot_metric = nn.Linear(slot_dim, slot_dim, bias=False)
        nn.init.eye_(self.slot_metric.weight)
        self.log_rbf_scale = nn.Parameter(torch.linspace(0.5, 3.0, 4))
        # softplus(0.05..0.85) ~ 0.72..1.20 spans the clean latent contact gap [0.54, 0.79]
        self.contact_radius = nn.Parameter(torch.linspace(-0.05, 0.75, n_heads))
        self.contact_sharp = nn.Parameter(torch.full((n_heads,), 4.5))

        self.edge_net = nn.Sequential(
            nn.Linear(3 * d_model + slot_dim + 5, d_model),
            nn.GELU(),
        )
        self.attn_logits = nn.Linear(d_model, n_heads)
        self.edge_val = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        slot_anchors: torch.Tensor,
        active_obj_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass over `(B, K, D)` object tokens; returns `(out, norm_attn (B, K, K))`."""
        bsz, k, d = x.shape
        h = self.norm1(x)
        h_i = h.unsqueeze(2).expand(bsz, k, k, d)
        h_j = h.unsqueeze(1).expand(bsz, k, k, d)

        # Pairwise relative latent slot vector & multi-scale RBF contact kernels
        s_proj = self.slot_metric(slot_anchors)  # (B, K, slot_dim)
        s_diff = s_proj.unsqueeze(1) - s_proj.unsqueeze(2)  # (B, K, K, slot_dim)
        dist_sq = s_diff.pow(2).sum(dim=-1, keepdim=True)  # (B, K, K, 1)
        dist = torch.sqrt(dist_sq + 1e-6)  # (B, K, K, 1)
        scales = torch.exp(self.log_rbf_scale).view(1, 1, 1, 4).clamp(0.05, 40.0)
        rbf = torch.exp(-dist_sq * scales)  # (B, K, K, 4)

        edge_in = torch.cat([h_i, h_j, h_j - h_i, s_diff, dist, rbf], dim=-1)
        edge_feat = self.edge_net(edge_in)  # (B, K, K, D)

        # Independent sigmoid interaction gates modulated by learned latent proximity gate
        sem_gates = torch.sigmoid(self.attn_logits(edge_feat).permute(0, 3, 1, 2))  # (B, H, K, K)
        rad = F.softplus(self.contact_radius).view(1, self.n_heads, 1, 1)
        sharp = F.softplus(self.contact_sharp).view(1, self.n_heads, 1, 1)
        prox_gates = torch.sigmoid(sharp * (rad - dist.squeeze(-1).unsqueeze(1)))  # (B, H, K, K)
        raw_gates = sem_gates * prox_gates

        eye = torch.eye(k, dtype=torch.bool, device=x.device).view(1, 1, k, k)
        pair_gates = raw_gates.masked_fill(eye, 0.0)
        if active_obj_mask is not None:
            key_inactive = (~active_obj_mask).view(bsz, 1, 1, k)
            pair_gates = pair_gates.masked_fill(key_inactive, 0.0)

        vals = self.edge_val(edge_feat).view(bsz, k, k, self.n_heads, self.head_dim)
        vals = vals.permute(0, 3, 1, 2, 4)  # (B, H, K, K, Hd)
        agg = (pair_gates.unsqueeze(-1) * vals).sum(dim=3)  # (B, H, K, Hd)
        agg = agg.permute(0, 2, 1, 3).reshape(bsz, k, d)

        x = x + self.self_net(h) + self.out_proj(agg)
        x = x + self.ff(self.norm2(x))

        self_g = torch.sigmoid(self.self_gate_logit(h)).mean(dim=-1)  # (B, K)
        attn_mat = pair_gates.mean(dim=1) + torch.diag_embed(self_g)  # (B, K, K)
        attn_norm = attn_mat / (attn_mat.sum(dim=-1, keepdim=True) + 1e-8)
        return x, attn_norm


class CausalJEPAPredictor(nn.Module):
    """Object-Centric Relational Transformer predictor for C-JEPA and Unmasked Object-JEPA.

    Compresses each object's `context_len`-frame history into 1 object token (K=4 total
    tokens per step vs. 64+ for patch-based models) and applies multi-head relational
    edge attention with SIGReg regularization.

    Supports:
      - `context_mask (B, L, K)`: Object-level latent masking (replaces masked context
        slots with a learned `[MASK]` embedding) for C-JEPA training & occluded inference.
      - `active_obj_mask (B, K)`: Physical object removal (`do(remove m)`), zeroing out
        attention weights from removed objects across all relational layers.
    """

    def __init__(
        self,
        slot_dim: int = 16,
        num_objects: int = NUM_OBJECTS,
        context_len: int = 3,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        dim_feedforward: int = 128,
    ) -> None:
        super().__init__()
        self.slot_dim = slot_dim
        self.num_objects = num_objects
        self.context_len = context_len
        self.d_model = d_model

        self.mask_slot = nn.Parameter(torch.zeros(slot_dim))
        # Permutation-equivariant role embedding: index 0 = agent striker, index 1 = passive blocks
        self.role_emb = nn.Parameter(torch.randn(2, d_model) * 0.04)

        ctx_in_dim = context_len * slot_dim + (context_len - 1) * slot_dim + context_len + 2
        self.temporal_enc = nn.Sequential(
            nn.Linear(ctx_in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.layers = nn.ModuleList(
            [
                RelationalEdgeAttentionLayer(d_model, n_heads, dim_feedforward, slot_dim=slot_dim)
                for _ in range(n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, slot_dim),
        )

    def _get_last_unmasked(
        self,
        context_slots: torch.Tensor,
        context_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Return each object's latest unmasked causal anchor `(B, K, slot_dim)`.

        When frame `t` is masked while `t-2` and `t-1` are visible, uses linear
        inertial extrapolation from the strictly unmasked past frames `(t-2, t-1)`
        (zero leakage of masked frame `t`), keeping latent contact geometry sharp.
        """
        if context_mask is None:
            return context_slots[:, -1]
        bsz, ctx_len, k, _ = context_slots.shape
        visible = ~context_mask
        time_idx = torch.arange(ctx_len, device=context_slots.device).view(1, ctx_len, 1)
        vis_scores = torch.where(visible, time_idx, torch.full_like(time_idx, -1))
        last_idx = vis_scores.argmax(dim=1)  # (B, K)
        gather_idx = last_idx.unsqueeze(1).unsqueeze(-1).expand(bsz, 1, k, self.slot_dim)
        base = context_slots.gather(dim=1, index=gather_idx).squeeze(1)

        if ctx_len >= 3:
            # If only frame t (-1) is masked while t-1 (-2) and t-2 (-3) are visible
            only_last_masked = context_mask[:, -1] & visible[:, -2] & visible[:, -3]
            extrap = context_slots[:, -2] + 0.94 * (context_slots[:, -2] - context_slots[:, -3])
            base = torch.where(only_last_masked.unsqueeze(-1), extrap, base)

        any_vis = visible.any(dim=1).unsqueeze(-1)
        return torch.where(any_vis, base, torch.zeros_like(base))

    def _encode_object_tokens(
        self,
        context_slots: torch.Tensor,
        action: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode `(B, L, K, slot_dim)` history + `(B, 2)` action into `(B, K, d_model)` tokens."""
        bsz, ctx_len, k, d = context_slots.shape
        assert ctx_len == self.context_len and k == self.num_objects

        if context_mask is None:
            mask_f = torch.zeros(bsz, ctx_len, k, dtype=context_slots.dtype, device=context_slots.device)
            masked_slots = context_slots
            diffs = context_slots[:, 1:] - context_slots[:, :-1]  # (B, L-1, K, D)
        else:
            m = context_mask  # (B, L, K) bool
            mask_f = m.to(context_slots.dtype)
            mask_val = self.mask_slot.view(1, 1, 1, d).expand_as(context_slots)
            masked_slots = torch.where(m.unsqueeze(-1), mask_val, context_slots)
            pair_vis = (~m[:, 1:]) & (~m[:, :-1])
            raw_diffs = context_slots[:, 1:] - context_slots[:, :-1]
            diffs = torch.where(pair_vis.unsqueeze(-1), raw_diffs, torch.zeros_like(raw_diffs))

        slots_flat = masked_slots.permute(0, 2, 1, 3).reshape(bsz, k, ctx_len * d)
        diffs_flat = diffs.permute(0, 2, 1, 3).reshape(bsz, k, (ctx_len - 1) * d)
        mask_flat = mask_f.permute(0, 2, 1)  # (B, K, L)

        act_per_obj = torch.zeros(bsz, k, 2, dtype=context_slots.dtype, device=context_slots.device)
        act_per_obj[:, 0, :] = action

        obj_in = torch.cat([slots_flat, diffs_flat, mask_flat, act_per_obj], dim=-1)
        role_ids = torch.ones(k, dtype=torch.long, device=context_slots.device)
        role_ids[0] = 0
        tokens = self.temporal_enc(obj_in) + self.role_emb[role_ids].unsqueeze(0)
        return tokens  # (B, K, d_model)

    def forward(
        self,
        context_slots: torch.Tensor,
        action: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        active_obj_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Predict next-step slots `(B, K, slot_dim)` (and optionally stacked attention weights)."""
        base = self._get_last_unmasked(context_slots, context_mask)
        x = self._encode_object_tokens(context_slots, action, context_mask=context_mask)
        attn_list = []
        for layer in self.layers:
            x, attn = layer(x, slot_anchors=base, active_obj_mask=active_obj_mask)
            if return_attn:
                attn_list.append(attn)

        delta = self.out_head(self.out_norm(x))  # (B, K, slot_dim)
        pred = base + delta

        if active_obj_mask is not None:
            pred = torch.where(active_obj_mask.unsqueeze(-1), pred, context_slots[:, -1])

        if return_attn:
            return pred, torch.stack(attn_list, dim=1)  # (B, n_layers, K, K)
        return pred, None

    def predict_next(
        self,
        context_slots: torch.Tensor,
        action: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        active_obj_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Convenience wrapper returning only predicted next slots `(B, K, slot_dim)`."""
        pred, _ = self.forward(
            context_slots,
            action,
            context_mask=context_mask,
            active_obj_mask=active_obj_mask,
            return_attn=False,
        )
        return pred

    def rollout(
        self,
        initial_context: torch.Tensor,
        actions: torch.Tensor,
        active_obj_mask: Optional[torch.Tensor] = None,
        initial_context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Autoregressively roll forward latent slots for `H = actions.shape[1]` steps."""
        ctx = initial_context
        ctx_mask = initial_context_mask
        horizon = actions.shape[1]
        preds = []
        for h in range(horizon):
            nxt = self.predict_next(
                ctx,
                actions[:, h],
                context_mask=ctx_mask,
                active_obj_mask=active_obj_mask,
            )
            preds.append(nxt)
            ctx = torch.cat([ctx[:, 1:], nxt.unsqueeze(1)], dim=1)
            if ctx_mask is not None:
                unmasked_new = torch.zeros_like(ctx_mask[:, :1])
                ctx_mask = torch.cat([ctx_mask[:, 1:], unmasked_new], dim=1)
        return torch.stack(preds, dim=1)

    def extract_object_attention(
        self,
        context_slots: torch.Tensor,
        action: torch.Tensor,
        active_obj_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Extract `(B, K, K)` query-object -> key-object relational attention matrix."""
        _, attn_all = self.forward(
            context_slots,
            action,
            context_mask=None,
            active_obj_mask=active_obj_mask,
            return_attn=True,
        )
        assert attn_all is not None
        return attn_all.mean(dim=1)  # (B, K, K)


class PatchTokenEncoder(nn.Module):
    """Spatial patch-token encoder mapping 32x32 RGB -> 64 (8x8) patch tokens."""

    def __init__(self, patch_size: int = 4, token_dim: int = 16, img_size: int = 32) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size  # 8
        self.num_tokens = self.grid_size * self.grid_size  # 64
        self.token_dim = token_dim

        self.patch_embed = nn.Conv2d(3, token_dim, kernel_size=patch_size, stride=patch_size)
        self.refine = nn.Conv2d(token_dim, token_dim, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(token_dim)

        # Unsupervised pixel decoder (matching ObjectSlotEncoder pretraining)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(token_dim, 24, kernel_size=patch_size, stride=patch_size),
            nn.GELU(),
            nn.Conv2d(24, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode `(B, 3, 32, 32)` -> `(B, 64, token_dim)` patch tokens."""
        h = F.gelu(self.patch_embed(frames))
        h = h + F.gelu(self.refine(h))
        tokens = h.flatten(2).transpose(1, 2)  # (B, 64, token_dim)
        return self.norm(tokens)

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        """Decode `(B, 64, token_dim)` -> `(B, 3, 32, 32)` RGB frame."""
        bsz = tokens.shape[0]
        feat = tokens.transpose(1, 2).reshape(bsz, self.token_dim, self.grid_size, self.grid_size)
        return self.decoder(feat)


class PatchTokenPredictor(nn.Module):
    """Transformer dynamics predictor over 64 spatial patch tokens (baseline for C-JEPA).

    Matches C-JEPA's Transformer depth, width, and attention heads, differing only in
    operating on dense 8x8=64 spatial patch tokens per frame instead of 4 object slots.
    """

    def __init__(
        self,
        num_tokens: int = 64,
        token_dim: int = 16,
        context_len: int = 2,
        d_model: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
        dim_feedforward: int = 128,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.context_len = context_len
        self.d_model = d_model

        self.tok_in = nn.Linear(token_dim, d_model)
        self.action_in = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_emb = nn.Parameter(torch.randn(num_tokens, d_model) * 0.04)
        self.time_emb = nn.Parameter(torch.randn(context_len, d_model) * 0.04)

        self.layers = nn.ModuleList(
            [RelationalTransformerLayer(d_model, n_heads, dim_feedforward) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, token_dim)

    def predict_next(self, context_tokens: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict next-frame 64 patch tokens `(B, 64, token_dim)` from `(B, L, 64, token_dim)`."""
        bsz, ctx_len, n_tok, _ = context_tokens.shape
        assert ctx_len == self.context_len and n_tok == self.num_tokens

        x = self.tok_in(context_tokens)
        x = (
            x
            + self.time_emb.view(1, ctx_len, 1, self.d_model)
            + self.pos_emb.view(1, 1, n_tok, self.d_model)
        )
        x_flat = x.reshape(bsz, ctx_len * n_tok, self.d_model)
        act_tok = self.action_in(action).unsqueeze(1)  # (B, 1, D)
        seq = torch.cat([x_flat, act_tok], dim=1)  # (B, L*64 + 1, D)

        for layer in self.layers:
            seq, _ = layer(seq, return_attn=False)

        # Read out delta from the most recent frame's 64 patch tokens
        last_slice = seq[:, (ctx_len - 1) * n_tok : ctx_len * n_tok, :]
        delta = self.out_head(self.out_norm(last_slice))
        return context_tokens[:, -1] + delta

    def rollout(self, initial_context: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Autoregressively roll forward 64 patch tokens for `H = actions.shape[1]` steps."""
        ctx = initial_context
        preds = []
        for h in range(actions.shape[1]):
            nxt = self.predict_next(ctx, actions[:, h])
            preds.append(nxt)
            ctx = torch.cat([ctx[:, 1:], nxt.unsqueeze(1)], dim=1)
        return torch.stack(preds, dim=1)


class LinearSlotPositionProbe(nn.Module):
    """Frozen-latent linear readout mapping object slot -> 2D position (evaluation only)."""

    def __init__(self, slot_dim: int = 16, num_objects: int = NUM_OBJECTS) -> None:
        super().__init__()
        self.num_objects = num_objects
        # Per-object linear heads (4 x (16 -> 2))
        self.heads = nn.ModuleList([nn.Linear(slot_dim, 2) for _ in range(num_objects)])

    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        """Map `(..., K, slot_dim)` -> `(..., K, 2)` predicted 2D coordinates."""
        outs = [self.heads[k](slots[..., k, :]) for k in range(self.num_objects)]
        return torch.stack(outs, dim=-2)
