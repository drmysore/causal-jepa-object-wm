"""Training utilities for ObjectSlotEncoder, C-JEPA, Unmasked Object-JEPA, and Patch-Token JEPA.

All encoders and world-model predictors are trained 100% self-supervised from raw
32x32 RGB frames and striker actions (zero state labels, zero counterfactual pairs).
A frozen-latent linear probe (`train_position_probe`) is fit post-hoc purely for
physical-coordinate evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from cjepa.env import NUM_OBJECTS, RolloutResult
from cjepa.model import (
    CausalJEPAPredictor,
    LinearSlotPositionProbe,
    ObjectSlotEncoder,
    PatchTokenEncoder,
    PatchTokenPredictor,
    sigreg_loss,
)


@dataclass
class TrainingConfig:
    """Hyperparameters tuned for fast, reproducible single-thread CPU experiments."""

    seed: int = 42
    slot_dim: int = 16
    patch_token_dim: int = 16
    d_model: int = 64
    n_layers: int = 3
    n_heads: int = 4
    context_len: int = 3
    rollout_steps: int = 3
    patch_context_len: int = 2
    patch_rollout_steps: int = 2
    slot_epochs: int = 16
    patch_enc_epochs: int = 12
    pred_epochs: int = 24
    patch_pred_epochs: int = 10
    batch_size: int = 64
    lr: float = 2.5e-3
    weight_decay: float = 1e-4
    sigreg_weight: float = 0.05
    mask_prob: float = 0.85


def set_seed(seed: int) -> None:
    """Set deterministic seeds for numpy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_object_context_mask(
    batch_size: int,
    context_len: int,
    num_objects: int = NUM_OBJECTS,
    mask_prob: float = 0.85,
    device: Optional[torch.device] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample C-JEPA object-level latent masks `(B, L, K)` (`True` = masked).

    For each sample selected with probability `mask_prob`, picks 1 or 2 objects and
    masks their recent context frames (`{t-1, t}` or `{t}`), keeping frame `0` (`t-2`)
    visible so initial positions are identifiable while forcing the relational
    transformer to infer collisions and momentum transfer across objects rather than
    copying independent per-object inertia shortcuts.
    """
    mask = torch.zeros(batch_size, context_len, num_objects, dtype=torch.bool, device=device)
    if context_len < 2 or mask_prob <= 0.0:
        return mask

    do_mask = torch.rand(batch_size, generator=generator, device=device) < mask_prob
    for b in range(batch_size):
        if not bool(do_mask[b]):
            continue
        # Pick 1 or 2 objects to mask
        n_obj = 1 if float(torch.rand(1, generator=generator, device=device).item()) < 0.55 else 2
        perm = torch.randperm(num_objects, generator=generator, device=device)[:n_obj]
        for obj_idx in perm.tolist():
            # Mask final context frame {t} (50%) or recent span {t-1, t} (50%)
            if context_len >= 3 and float(torch.rand(1, generator=generator, device=device).item()) < 0.50:
                mask[b, -2:, obj_idx] = True
            else:
                mask[b, -1, obj_idx] = True
    return mask


def train_slot_encoder(
    episodes: List[RolloutResult],
    cfg: TrainingConfig,
) -> Tuple[ObjectSlotEncoder, Dict[str, List[float]]]:
    """Unsupervised RGB + SIGReg pretraining of `ObjectSlotEncoder` (zero state labels)."""
    set_seed(cfg.seed)
    frames_np = np.concatenate([ep.frames for ep in episodes], axis=0)
    # Subsample up to 900 diverse frames for fast CPU convergence
    rng = np.random.default_rng(cfg.seed)
    n_use = min(len(frames_np), 900)
    idx = rng.choice(len(frames_np), size=n_use, replace=False)
    frames_t = torch.from_numpy(frames_np[idx])  # (N, 3, 32, 32)

    encoder = ObjectSlotEncoder(num_objects=NUM_OBJECTS, slot_dim=cfg.slot_dim)
    opt = torch.optim.AdamW(encoder.parameters(), lr=5e-3, weight_decay=cfg.weight_decay)

    history: Dict[str, List[float]] = {"recon_mse": [], "sigreg": []}
    bsz = 128

    encoder.train()
    for _ in range(cfg.slot_epochs):
        perm = torch.randperm(n_use)
        ep_recon = 0.0
        ep_sig = 0.0
        n_batches = 0
        for start in range(0, n_use, bsz):
            batch = frames_t[perm[start : start + bsz]]
            if len(batch) < 8:
                continue
            slots = encoder(batch)
            recon = encoder.decode(slots)
            loss_recon = F.mse_loss(recon, batch)
            loss_sig = sigreg_loss(slots, num_slices=24, num_knots=13)
            loss = loss_recon + 0.02 * loss_sig

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 2.0)
            opt.step()

            ep_recon += float(loss_recon.item())
            ep_sig += float(loss_sig.item())
            n_batches += 1

        history["recon_mse"].append(ep_recon / max(1, n_batches))
        history["sigreg"].append(ep_sig / max(1, n_batches))

    encoder.eval()
    return encoder, history


def train_patch_encoder(
    episodes: List[RolloutResult],
    cfg: TrainingConfig,
) -> Tuple[PatchTokenEncoder, Dict[str, List[float]]]:
    """Unsupervised RGB + SIGReg pretraining of 64-token `PatchTokenEncoder`."""
    set_seed(cfg.seed + 7)
    frames_np = np.concatenate([ep.frames for ep in episodes], axis=0)
    rng = np.random.default_rng(cfg.seed + 7)
    n_use = min(len(frames_np), 900)
    idx = rng.choice(len(frames_np), size=n_use, replace=False)
    frames_t = torch.from_numpy(frames_np[idx])

    encoder = PatchTokenEncoder(patch_size=4, token_dim=cfg.patch_token_dim)
    opt = torch.optim.AdamW(encoder.parameters(), lr=4e-3, weight_decay=cfg.weight_decay)

    history: Dict[str, List[float]] = {"recon_mse": [], "sigreg": []}
    bsz = 128

    encoder.train()
    for _ in range(cfg.patch_enc_epochs):
        perm = torch.randperm(n_use)
        ep_recon = 0.0
        ep_sig = 0.0
        n_batches = 0
        for start in range(0, n_use, bsz):
            batch = frames_t[perm[start : start + bsz]]
            if len(batch) < 8:
                continue
            tokens = encoder(batch)
            recon = encoder.decode(tokens)
            loss_recon = F.mse_loss(recon, batch)
            loss_sig = sigreg_loss(tokens, num_slices=24, num_knots=13)
            loss = loss_recon + 0.005 * loss_sig

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 2.0)
            opt.step()

            ep_recon += float(loss_recon.item())
            ep_sig += float(loss_sig.item())
            n_batches += 1

        history["recon_mse"].append(ep_recon / max(1, n_batches))
        history["sigreg"].append(ep_sig / max(1, n_batches))

    encoder.eval()
    return encoder, history


@torch.no_grad()
def encode_episodes_slots(
    encoder: ObjectSlotEncoder,
    episodes: List[RolloutResult],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode all episodes into `(N_ep, T+1, K, slot_dim)` slots & `(N_ep, T+1, K)` presence."""
    encoder.eval()
    all_frames = np.stack([ep.frames for ep in episodes], axis=0)  # (N_ep, T+1, 3, 32, 32)
    n_ep, n_steps = all_frames.shape[:2]
    flat = torch.from_numpy(all_frames.reshape(-1, 3, 32, 32))

    slot_chunks = []
    pres_chunks = []
    for start in range(0, len(flat), 256):
        s, p, _ = encoder.encode_with_details(flat[start : start + 256])
        slot_chunks.append(s)
        pres_chunks.append(p)

    slots = torch.cat(slot_chunks, dim=0).reshape(n_ep, n_steps, NUM_OBJECTS, encoder.slot_dim)
    pres = torch.cat(pres_chunks, dim=0).reshape(n_ep, n_steps, NUM_OBJECTS)
    return slots, pres


@torch.no_grad()
def encode_episodes_patches(
    encoder: PatchTokenEncoder,
    episodes: List[RolloutResult],
) -> torch.Tensor:
    """Encode all episodes into `(N_ep, T+1, 64, token_dim)` patch tokens."""
    encoder.eval()
    all_frames = np.stack([ep.frames for ep in episodes], axis=0)
    n_ep, n_steps = all_frames.shape[:2]
    flat = torch.from_numpy(all_frames.reshape(-1, 3, 32, 32))

    chunks = []
    for start in range(0, len(flat), 256):
        chunks.append(encoder(flat[start : start + 256]))
    return torch.cat(chunks, dim=0).reshape(n_ep, n_steps, encoder.num_tokens, encoder.token_dim)


def _extract_windows(
    latents: torch.Tensor,
    actions: torch.Tensor,
    context_len: int,
    rollout_steps: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build sliding `(context, future_actions, future_targets)` windows from episodes."""
    n_ep, n_frames = latents.shape[:2]
    win_len = context_len + rollout_steps
    ctx_list, act_list, tgt_list = [], [], []
    for ep in range(n_ep):
        for start in range(0, n_frames - win_len + 1):
            ctx_end = start + context_len
            ctx_list.append(latents[ep, start:ctx_end])
            # Action a_t transitions frame t -> t+1
            act_list.append(actions[ep, ctx_end - 1 : ctx_end - 1 + rollout_steps])
            tgt_list.append(latents[ep, ctx_end : ctx_end + rollout_steps])
    return torch.stack(ctx_list, dim=0), torch.stack(act_list, dim=0), torch.stack(tgt_list, dim=0)


def train_object_predictor(
    encoded_slots: torch.Tensor,
    actions: torch.Tensor,
    cfg: TrainingConfig,
    object_masking: bool = True,
    seed_offset: int = 0,
) -> Tuple[CausalJEPAPredictor, Dict[str, List[float]]]:
    """Train `CausalJEPAPredictor` with (C-JEPA) or without (Unmasked Object-JEPA) object masking.

    Both models share the exact same architecture, frozen object-slot dataset,
    self-supervised latent-motion weighting, SIGReg regularization, optimizer, and
    epoch budget — isolating the causal effect of object-level latent masking.
    """
    set_seed(cfg.seed + seed_offset)
    ctx_all, act_all, tgt_all = _extract_windows(
        encoded_slots, actions, context_len=cfg.context_len, rollout_steps=cfg.rollout_steps
    )
    # Self-supervised temporal-change weighting (pure latent delta norm; zero state/collision labels)
    prev_all = torch.cat([ctx_all[:, -1:], tgt_all[:, :-1]], dim=1)  # (N, H, K, D)
    motion_mag = (tgt_all - prev_all).norm(dim=-1, keepdim=True)  # (N, H, K, 1)
    weights_all = 1.0 + 18.0 * motion_mag
    n_samples = len(ctx_all)

    predictor = CausalJEPAPredictor(
        slot_dim=encoded_slots.shape[-1],
        num_objects=NUM_OBJECTS,
        context_len=cfg.context_len,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        dim_feedforward=cfg.d_model * 2,
    )
    opt = torch.optim.AdamW(predictor.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.pred_epochs, eta_min=2e-4)

    gen = torch.Generator().manual_seed(cfg.seed + seed_offset + 100)
    history: Dict[str, List[float]] = {"pred_mse": [], "sigreg": []}

    predictor.train()
    for _ in range(cfg.pred_epochs):
        perm = torch.randperm(n_samples, generator=gen)
        ep_mse = 0.0
        ep_sig = 0.0
        n_batches = 0
        for start in range(0, n_samples, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            if len(idx) < 8:
                continue
            b_ctx = ctx_all[idx]
            b_act = act_all[idx]
            b_tgt = tgt_all[idx]
            b_w = weights_all[idx]

            ctx_mask = (
                sample_object_context_mask(
                    len(idx),
                    cfg.context_len,
                    NUM_OBJECTS,
                    mask_prob=cfg.mask_prob,
                    device=b_ctx.device,
                    generator=gen,
                )
                if object_masking
                else None
            )

            preds = predictor.rollout(b_ctx, b_act, initial_context_mask=ctx_mask)
            loss_mse = (b_w * (preds - b_tgt).pow(2)).mean()
            # Apply SIGReg on standardized predicted slots to keep latent geometry isotropic
            preds_norm = (preds - preds.mean(dim=(0, 1, 2), keepdim=True)) / (
                preds.std(dim=(0, 1, 2), keepdim=True) + 1e-4
            )
            loss_sig = sigreg_loss(preds_norm, num_slices=16, num_knots=11)
            loss = loss_mse + cfg.sigreg_weight * loss_sig

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), 2.0)
            opt.step()

            ep_mse += float(loss_mse.item())
            ep_sig += float(loss_sig.item())
            n_batches += 1

        sched.step()
        history["pred_mse"].append(ep_mse / max(1, n_batches))
        history["sigreg"].append(ep_sig / max(1, n_batches))

    predictor.eval()
    return predictor, history


def train_patch_predictor(
    encoded_patches: torch.Tensor,
    actions: torch.Tensor,
    cfg: TrainingConfig,
) -> Tuple[PatchTokenPredictor, Dict[str, List[float]]]:
    """Train 64-token `PatchTokenPredictor` baseline with JEPA MSE + SIGReg."""
    set_seed(cfg.seed + 500)
    ctx_all, act_all, tgt_all = _extract_windows(
        encoded_patches,
        actions,
        context_len=cfg.patch_context_len,
        rollout_steps=cfg.patch_rollout_steps,
    )
    # Subsample up to 512 windows for crisp CPU budget while preserving convergence
    n_total = len(ctx_all)
    gen = torch.Generator().manual_seed(cfg.seed + 501)
    n_use = min(n_total, 512)
    keep = torch.randperm(n_total, generator=gen)[:n_use]
    ctx_all = ctx_all[keep]
    act_all = act_all[keep]
    tgt_all = tgt_all[keep]

    predictor = PatchTokenPredictor(
        num_tokens=encoded_patches.shape[2],
        token_dim=encoded_patches.shape[3],
        context_len=cfg.patch_context_len,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        dim_feedforward=cfg.d_model * 2,
    )
    opt = torch.optim.AdamW(predictor.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.patch_pred_epochs, eta_min=1e-4
    )

    history: Dict[str, List[float]] = {"pred_mse": [], "sigreg": []}
    predictor.train()
    for _ in range(cfg.patch_pred_epochs):
        perm = torch.randperm(n_use, generator=gen)
        ep_mse = 0.0
        ep_sig = 0.0
        n_batches = 0
        for start in range(0, n_use, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            if len(idx) < 8:
                continue
            b_ctx = ctx_all[idx]
            b_act = act_all[idx]
            b_tgt = tgt_all[idx]

            preds = predictor.rollout(b_ctx, b_act)
            loss_mse = F.mse_loss(preds, b_tgt)
            loss_sig = sigreg_loss(preds, num_slices=16, num_knots=11)
            loss = loss_mse + cfg.sigreg_weight * loss_sig

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), 2.0)
            opt.step()

            ep_mse += float(loss_mse.item())
            ep_sig += float(loss_sig.item())
            n_batches += 1

        sched.step()
        history["pred_mse"].append(ep_mse / max(1, n_batches))
        history["sigreg"].append(ep_sig / max(1, n_batches))

    predictor.eval()
    return predictor, history


def train_position_probe(
    encoded_slots: torch.Tensor,
    positions: np.ndarray,
    ridge_alpha: float = 1.0,
) -> Tuple[LinearSlotPositionProbe, float]:
    """Fit exact closed-form Ridge linear probe mapping frozen object slots -> (x, y).

    Used strictly post-hoc for physical-space evaluation and plotting; never used
    during encoder pretraining, JEPA dynamics training, or MPC control.
    """
    flat_slots = encoded_slots.detach().reshape(-1, NUM_OBJECTS, encoded_slots.shape[-1])
    flat_pos = torch.from_numpy(positions.reshape(-1, NUM_OBJECTS, 2).astype(np.float32))
    n = flat_slots.shape[0]
    slot_dim = flat_slots.shape[-1]

    probe = LinearSlotPositionProbe(slot_dim=slot_dim, num_objects=NUM_OBJECTS)
    ones = torch.ones(n, 1, dtype=torch.float32)

    with torch.no_grad():
        for k in range(NUM_OBJECTS):
            x = torch.cat([flat_slots[:, k, :], ones], dim=-1)  # (N, D+1)
            y = flat_pos[:, k, :]  # (N, 2)
            eye = torch.eye(slot_dim + 1, dtype=torch.float32)
            eye[-1, -1] = 0.0  # Do not regularize bias
            w = torch.linalg.solve(x.T @ x + ridge_alpha * eye, x.T @ y)  # (D+1, 2)
            probe.heads[k].weight.copy_(w[:-1].T)
            probe.heads[k].bias.copy_(w[-1])

        pred = probe(flat_slots)
        ss_res = float((pred - flat_pos).pow(2).sum().item())
        ss_tot = float((flat_pos - flat_pos.mean(dim=0, keepdim=True)).pow(2).sum().item())
        r2 = 1.0 - ss_res / max(ss_tot, 1e-8)

    probe.eval()
    return probe, r2
