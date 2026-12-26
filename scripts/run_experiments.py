#!/usr/bin/env python3
"""End-to-end reproducible Causal-JEPA (C-JEPA) experiment suite.

Trains and benchmarks:
  1. C-JEPA (Object-Masked, 4 object tokens + SIGReg)
  2. Unmasked Object-JEPA (4 object tokens + SIGReg, no object masking)
  3. Patch-Token JEPA (64 spatial patch tokens + SIGReg)

Evaluates:
  - Counterfactual object-removal interventions (`do(remove m)` in latent space)
  - Occluded / masked-object causal inference on collision windows
  - Multi-object prediction error split by collision vs. free-motion steps
  - Cross-object relational attention patterns
  - Token-efficiency and closed-loop CEM-MPC goal-pushing control

Saves all measured metrics to `results/metrics.json` and generates:
  - `results/counterfactual_interventions.png`
  - `results/token_efficiency_mpc.png`
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Enforce single-threaded execution for deterministic, contention-free CPU runs
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_num_threads(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cjepa.env import (
    NUM_OBJECTS,
    OBJECT_COLORS,
    OBJECT_NAMES,
    CounterfactualQuery,
    MultiObjectCollisionEnv,
    RolloutResult,
    generate_counterfactual_benchmark,
    generate_factual_dataset,
    generate_goal_push_tasks,
)
from cjepa.model import (
    CausalJEPAPredictor,
    LinearSlotPositionProbe,
    ObjectSlotEncoder,
)
from cjepa.planner import (
    MPCConfig,
    MPCTaskTrace,
    ObjectSlotMPCPlanner,
    PatchTokenMPCPlanner,
    evaluate_mpc_planner,
)
from cjepa.train import (
    TrainingConfig,
    encode_episodes_patches,
    encode_episodes_slots,
    set_seed,
    train_object_predictor,
    train_patch_encoder,
    train_patch_predictor,
    train_position_probe,
    train_slot_encoder,
)


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R^2."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-8)


@torch.no_grad()
def evaluate_collision_vs_free(
    predictor: CausalJEPAPredictor,
    probe: LinearSlotPositionProbe,
    test_slots: torch.Tensor,
    test_episodes: List[RolloutResult],
    context_len: int = 3,
    horizon: int = 3,
) -> Dict[str, Any]:
    """Evaluate multi-step prediction MSE split by collision vs. free-motion windows,
    plus masked-object causal inference on collision windows and cross-object attention."""
    predictor.eval()
    probe.eval()

    col_lat_mse, free_lat_mse = [], []
    col_pos_mse, free_pos_mse = [], []
    masked_col_lat_mse, masked_col_pos_mse = [], []
    masked_true_pos, masked_pred_pos = [], []
    masked_true_disp, masked_pred_disp = [], []
    attn_col_list = []

    actions_all = torch.from_numpy(np.stack([ep.actions for ep in test_episodes], axis=0))

    for ep_idx, ep in enumerate(test_episodes):
        n_frames = len(ep.frames)
        for start in range(0, n_frames - context_len - horizon + 1):
            ctx_end = start + context_len
            ctx = test_slots[ep_idx, start:ctx_end].unsqueeze(0)  # (1, L, 4, D)
            act = actions_all[ep_idx, ctx_end - 1 : ctx_end - 1 + horizon].unsqueeze(0)  # (1, H, 2)
            tgt_slots = test_slots[ep_idx, ctx_end : ctx_end + horizon]  # (H, 4, D)
            tgt_pos = ep.positions[ctx_end : ctx_end + horizon]  # (H, 4, 2)

            # Standard unmasked rollout
            pred_slots = predictor.rollout(ctx, act)[0]  # (H, 4, D)
            pred_pos = probe(pred_slots).numpy()  # (H, 4, 2)

            lat_err = float((pred_slots - tgt_slots).pow(2).mean().item())
            pos_err = float(np.mean((pred_pos - tgt_pos) ** 2))

            win_col = bool(np.any(ep.had_collision[ctx_end - 1 : ctx_end - 1 + horizon]))
            if win_col:
                col_lat_mse.append(lat_err)
                col_pos_mse.append(pos_err)

                attn_mat = predictor.extract_object_attention(ctx, act[:, 0])[0].numpy()  # (4, 4)
                attn_col_list.append(attn_mat)

                # Masked-object causal inference: mask colliding passive object in recent context {t-1, t}
                collided_objs = np.where(
                    np.any(ep.object_collided[ctx_end - 2 : ctx_end - 1 + horizon], axis=0)
                )[0]
                passive_col = [int(k) for k in collided_objs if k != 0]
                mask_obj = passive_col[0] if passive_col else 1
                ctx_mask = torch.zeros(1, context_len, NUM_OBJECTS, dtype=torch.bool)
                ctx_mask[0, -2:, mask_obj] = True

                m_pred_slots = predictor.rollout(ctx, act, initial_context_mask=ctx_mask)[0]
                m_pred_pos = probe(m_pred_slots).numpy()
                masked_col_lat_mse.append(
                    float((m_pred_slots[:, mask_obj] - tgt_slots[:, mask_obj]).pow(2).mean().item())
                )
                masked_col_pos_mse.append(
                    float(np.mean((m_pred_pos[:, mask_obj] - tgt_pos[:, mask_obj]) ** 2))
                )
                anchor_pos = ep.positions[start, mask_obj]
                masked_true_pos.append(tgt_pos[-1, mask_obj])
                masked_pred_pos.append(m_pred_pos[-1, mask_obj])
                masked_true_disp.append(tgt_pos[-1, mask_obj] - anchor_pos)
                masked_pred_disp.append(m_pred_pos[-1, mask_obj] - anchor_pos)
            else:
                free_lat_mse.append(lat_err)
                free_pos_mse.append(pos_err)

    mean_attn = np.mean(attn_col_list, axis=0) if attn_col_list else np.eye(NUM_OBJECTS)
    off_diag_mask = ~np.eye(NUM_OBJECTS, dtype=bool)
    off_diag_attn = float(mean_attn[off_diag_mask].sum() / float(NUM_OBJECTS))

    masked_r2 = (
        compute_r2(np.asarray(masked_true_pos), np.asarray(masked_pred_pos))
        if masked_true_pos
        else 0.0
    )
    masked_disp_r2 = (
        compute_r2(np.asarray(masked_true_disp), np.asarray(masked_pred_disp))
        if masked_true_disp
        else 0.0
    )

    return {
        "collision_latent_mse": float(np.mean(col_lat_mse)),
        "free_motion_latent_mse": float(np.mean(free_lat_mse)),
        "collision_pos_mse": float(np.mean(col_pos_mse)),
        "free_motion_pos_mse": float(np.mean(free_pos_mse)),
        "collision_pos_rmse": float(np.sqrt(np.mean(col_pos_mse))),
        "free_motion_pos_rmse": float(np.sqrt(np.mean(free_pos_mse))),
        "masked_collision_latent_mse": float(np.mean(masked_col_lat_mse)),
        "masked_collision_pos_mse": float(np.mean(masked_col_pos_mse)),
        "masked_collision_pos_rmse": float(np.sqrt(np.mean(masked_col_pos_mse))),
        "masked_collision_pos_r2": float(masked_r2),
        "masked_collision_disp_r2": float(masked_disp_r2),
        "n_collision_windows": int(len(col_lat_mse)),
        "n_free_windows": int(len(free_lat_mse)),
        "mean_collision_attention": mean_attn.tolist(),
        "off_diagonal_attention_share": off_diag_attn,
    }


@torch.no_grad()
def evaluate_counterfactual_interventions(
    encoder: ObjectSlotEncoder,
    predictor: CausalJEPAPredictor,
    probe: LinearSlotPositionProbe,
    queries: List[CounterfactualQuery],
    move_threshold: float = 0.055,
) -> Dict[str, Any]:
    """Evaluate zero-shot latent object-removal interventions `do(remove m)`.

    Encodes ONLY the factual initial context frames `(0..L-1)` into 4 object slots,
    then intervenes purely in latent space by dropping slot `remove_idx`
    (`active_obj_mask[remove_idx] = False`) and rolling forward `H` steps.
    """
    encoder.eval()
    predictor.eval()
    probe.eval()

    true_cf_disp, pred_cf_disp = [], []
    true_cf_pos, pred_cf_pos = [], []
    true_delta_disp, pred_delta_disp = [], []
    cf_outcome_correct = []
    pair_causal_correct = []
    masked_cf_outcome_correct = []
    masked_cf_true_disp, masked_cf_pred_disp = [], []
    family_acc: Dict[str, List[float]] = {
        "relay_removal": [],
        "blocker_removal": [],
        "distractor_invariance": [],
    }
    presence_when_present, presence_when_removed = [], []

    for q in queries:
        L = q.context_len
        H = len(q.actions) - (L - 1)

        # Encode factual context frames (all 4 objects present)
        f_ctx_frames = torch.from_numpy(q.factual.frames[:L])  # (L, 3, 32, 32)
        f_ctx_slots, f_pres, _ = encoder.encode_with_details(f_ctx_frames)
        presence_when_present.append(float(f_pres[:, q.remove_idx].mean().item()))

        # Also verify pixel-level absence detection on counterfactual initial frame
        c_ctx_frames = torch.from_numpy(q.counterfactual.frames[:1])
        _, c_pres, _ = encoder.encode_with_details(c_ctx_frames)
        presence_when_removed.append(float(c_pres[0, q.remove_idx].item()))

        act_future = torch.from_numpy(q.actions[L - 1 : L - 1 + H]).unsqueeze(0)  # (1, H, 2)
        ctx_in = f_ctx_slots.unsqueeze(0)  # (1, L, 4, D)

        # 1. Factual rollout (all 4 objects active)
        f_pred_slots = predictor.rollout(ctx_in, act_future)[0]  # (H, 4, D)
        f_pred_pos = probe(f_pred_slots).numpy()  # (H, 4, 2)
        init_pos = probe(f_ctx_slots[0]).numpy()  # (4, 2)

        # 2. Latent intervention do(remove remove_idx): drop remove_idx in latent space!
        cf_active = torch.ones(1, NUM_OBJECTS, dtype=torch.bool)
        cf_active[0, q.remove_idx] = False
        c_pred_slots = predictor.rollout(ctx_in, act_future, active_obj_mask=cf_active)[0]
        c_pred_pos = probe(c_pred_slots).numpy()  # (H, 4, 2)

        # 3. Partially-observed latent intervention: remove `remove_idx` while Target & Striker
        #    have recent context frame t masked (tests causal reasoning under latent occlusion)
        occ_mask = torch.zeros(1, L, NUM_OBJECTS, dtype=torch.bool)
        occ_mask[0, -2:, 0] = True  # Striker occluded in recent frames {t-1, t}
        mc_pred_slots = predictor.rollout(
            ctx_in, act_future, active_obj_mask=cf_active, initial_context_mask=occ_mask
        )[0]
        mc_pred_pos = probe(mc_pred_slots).numpy()

        t_idx = q.target_idx
        p_f_disp = float(np.linalg.norm(f_pred_pos[-1, t_idx] - init_pos[t_idx]))
        p_c_disp = float(np.linalg.norm(c_pred_pos[-1, t_idx] - init_pos[t_idx]))
        p_mc_disp = float(np.linalg.norm(mc_pred_pos[-1, t_idx] - init_pos[t_idx]))
        p_f_moves = p_f_disp > move_threshold
        p_c_moves = p_c_disp > move_threshold
        p_mc_moves = p_mc_disp > move_threshold

        true_cf_disp.append(q.cf_target_disp)
        pred_cf_disp.append(p_c_disp)
        true_cf_pos.append(q.counterfactual.positions[-1, t_idx])
        pred_cf_pos.append(c_pred_pos[-1, t_idx])
        true_delta_disp.append(q.cf_target_disp - q.factual_target_disp)
        pred_delta_disp.append(p_c_disp - p_f_disp)
        masked_cf_true_disp.append(q.cf_target_disp)
        masked_cf_pred_disp.append(p_mc_disp)

        cf_ok = float(p_c_moves == q.cf_target_moves)
        pair_ok = float((p_c_moves == q.cf_target_moves) and (p_f_moves == q.factual_target_moves))
        mc_ok = float(p_mc_moves == q.cf_target_moves)
        cf_outcome_correct.append(cf_ok)
        pair_causal_correct.append(pair_ok)
        masked_cf_outcome_correct.append(mc_ok)
        family_acc[q.family].append(cf_ok)

    true_cf_disp_arr = np.asarray(true_cf_disp)
    pred_cf_disp_arr = np.asarray(pred_cf_disp)
    true_cf_pos_arr = np.asarray(true_cf_pos)
    pred_cf_pos_arr = np.asarray(pred_cf_pos)
    true_delta_arr = np.asarray(true_delta_disp)
    pred_delta_arr = np.asarray(pred_delta_disp)

    return {
        "cf_outcome_accuracy": float(np.mean(cf_outcome_correct)),
        "pair_causal_accuracy": float(np.mean(pair_causal_correct)),
        "masked_cf_outcome_accuracy": float(np.mean(masked_cf_outcome_correct)),
        "masked_cf_disp_r2": float(
            compute_r2(np.asarray(masked_cf_true_disp), np.asarray(masked_cf_pred_disp))
        ),
        "cf_disp_r2": float(compute_r2(true_cf_disp_arr, pred_cf_disp_arr)),
        "cf_final_pos_r2": float(compute_r2(true_cf_pos_arr, pred_cf_pos_arr)),
        "causal_effect_delta_r2": float(compute_r2(true_delta_arr, pred_delta_arr)),
        "cf_final_pos_rmse": float(np.sqrt(np.mean((true_cf_pos_arr - pred_cf_pos_arr) ** 2))),
        "family_accuracy": {k: float(np.mean(v)) for k, v in family_acc.items()},
        "slot_presence_when_present": float(np.mean(presence_when_present)),
        "slot_presence_when_removed": float(np.mean(presence_when_removed)),
        "n_queries": int(len(queries)),
    }


def plot_counterfactual_and_attention(
    cjepa_cf: Dict[str, Any],
    unmasked_cf: Dict[str, Any],
    cjepa_dyn: Dict[str, Any],
    unmasked_dyn: Dict[str, Any],
    out_path: Path,
) -> None:
    """Generate publication-quality `results/counterfactual_interventions.png`."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(16.8, 5.3), dpi=180)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.48, 1.08, 0.88, 0.92], wspace=0.42)

    c_cjepa = "#2563EB"  # vivid cobalt blue
    c_unmasked = "#94A3B8"  # cool slate gray

    # Panel A: Counterfactual Intervention Accuracy & R^2
    ax1 = fig.add_subplot(gs[0, 0])
    labels = [
        "CF\nAcc.",
        "Occl. CF\nAcc.",
        "CF Pos.\n$R^2$",
        "CF Disp.\n$R^2$",
        "Masked\nDisp. $R^2$",
    ]
    cj_raw = [
        cjepa_cf["cf_outcome_accuracy"],
        cjepa_cf["masked_cf_outcome_accuracy"],
        cjepa_cf["cf_final_pos_r2"],
        cjepa_cf["cf_disp_r2"],
        cjepa_dyn["masked_collision_disp_r2"],
    ]
    un_raw = [
        unmasked_cf["cf_outcome_accuracy"],
        unmasked_cf["masked_cf_outcome_accuracy"],
        unmasked_cf["cf_final_pos_r2"],
        unmasked_cf["cf_disp_r2"],
        unmasked_dyn["masked_collision_disp_r2"],
    ]
    cj_vals = [max(0.0, v) for v in cj_raw]
    un_vals = [max(0.0, v) for v in un_raw]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, cj_vals, width=w, color=c_cjepa, label="C-JEPA (Object-Masked)")
    b2 = ax1.bar(x + w / 2, un_vals, width=w, color=c_unmasked, label="Unmasked Object-JEPA")
    for bars, raw_vals in ((b1, cj_raw), (b2, un_raw)):
        for bar, rv in zip(bars, raw_vals):
            h = bar.get_height()
            txt = f"{rv:.2f}"
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.02,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#DC2626" if rv < 0 else "#111827",
                fontweight="bold" if bars is b1 else "normal",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Score (higher is better)")
    ax1.set_title("A. Counterfactual & Masked Reasoning", pad=10)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Multi-Object Prediction Error (Collision vs Free Motion vs Masked Collision)
    ax2 = fig.add_subplot(gs[0, 1])
    err_labels = ["Free\nMotion", "Collision\nSteps", "Masked\nCollision"]
    cj_errs = [
        cjepa_dyn["free_motion_pos_rmse"],
        cjepa_dyn["collision_pos_rmse"],
        cjepa_dyn["masked_collision_pos_rmse"],
    ]
    un_errs = [
        unmasked_dyn["free_motion_pos_rmse"],
        unmasked_dyn["collision_pos_rmse"],
        unmasked_dyn["masked_collision_pos_rmse"],
    ]
    xe = np.arange(len(err_labels))
    e1 = ax2.bar(xe - w / 2, cj_errs, width=w, color=c_cjepa, label="C-JEPA")
    e2 = ax2.bar(xe + w / 2, un_errs, width=w, color=c_unmasked, label="Unmasked")
    for bars in (e1, e2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.0012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold" if bars is e1 else "normal",
            )
    ax2.set_xticks(xe)
    ax2.set_xticklabels(err_labels, fontsize=8.8)
    ax2.set_ylim(0, max(max(cj_errs), max(un_errs)) * 1.28)
    ax2.set_ylabel("Position RMSE (lower is better)")
    ax2.set_title("B. Interaction Prediction Error", pad=10)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C & D: 4x4 Cross-Object Attention Heatmaps on Collision Steps
    short_names = ["Striker", "Relay", "Target", "Blocker"]
    cj_attn = np.asarray(cjepa_dyn["mean_collision_attention"])
    un_attn = np.asarray(unmasked_dyn["mean_collision_attention"])
    vmax = max(float(cj_attn.max()), float(un_attn.max()), 0.5)

    for idx, (mat, title_str) in enumerate(
        [
            (
                cj_attn,
                f"C. C-JEPA Attention\n(Off-diag: {cjepa_dyn['off_diagonal_attention_share']*100:.1f}%)",
            ),
            (
                un_attn,
                f"D. Unmasked Attention\n(Off-diag: {unmasked_dyn['off_diagonal_attention_share']*100:.1f}%)",
            ),
        ]
    ):
        ax = fig.add_subplot(gs[0, 2 + idx])
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=vmax)
        ax.set_xticks(range(NUM_OBJECTS))
        ax.set_yticks(range(NUM_OBJECTS))
        ax.set_xticklabels(short_names, rotation=32, ha="right", fontsize=8.5)
        ax.set_yticklabels(short_names if idx == 0 else [""] * NUM_OBJECTS, fontsize=8.5)
        ax.set_xlabel("Context Object (Key)", fontsize=8.5)
        if idx == 0:
            ax.set_ylabel("Predicted Object (Query)", fontsize=8.5)
        ax.set_title(title_str, fontsize=10, pad=8)
        for r in range(NUM_OBJECTS):
            for c in range(NUM_OBJECTS):
                val = mat[r, c]
                ax.text(
                    c,
                    r,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if val > 0.55 * vmax else "#111827",
                    fontweight="bold" if r != c and val > 0.15 else "normal",
                )
        if idx == 1:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.05)

    fig.suptitle(
        "Causal-JEPA (C-JEPA) vs. Unmasked Object-JEPA: Counterfactual Reasoning & Relational Attention",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_token_efficiency_and_mpc(
    cjepa_mpc: Dict[str, float],
    unmasked_mpc: Dict[str, float],
    patch_mpc: Dict[str, float],
    cjepa_traces: List[MPCTaskTrace],
    patch_traces: List[MPCTaskTrace],
    out_path: Path,
) -> None:
    """Generate publication-quality `results/token_efficiency_mpc.png`."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(16.0, 5.4), dpi=180)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.35], wspace=0.38)

    c_cjepa = "#2563EB"
    c_unmasked = "#64748B"
    c_patch = "#EF4444"

    # Panel A: Latent Token Count & MPC Planning Latency
    ax1 = fig.add_subplot(gs[0, 0])
    models = ["C-JEPA\n(4 Object Slots)", "Patch-Token JEPA\n(8x8 = 64 Patches)"]
    latencies = [
        cjepa_mpc["mean_latency_ms_per_step"],
        patch_mpc["mean_latency_ms_per_step"],
    ]
    tokens = [int(cjepa_mpc["tokens_per_frame"]), int(patch_mpc["tokens_per_frame"])]
    speedup = patch_mpc["mean_latency_ms_per_step"] / max(cjepa_mpc["mean_latency_ms_per_step"], 1e-6)
    tok_red = (1.0 - tokens[0] / float(tokens[1])) * 100.0

    bars = ax1.bar([0, 1], latencies, width=0.50, color=[c_cjepa, c_patch])
    for bar, lat, tok in zip(bars, latencies, tokens):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            lat + max(latencies) * 0.03,
            f"{lat:.1f} ms/step\n({tok} tokens)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(models, fontsize=9)
    ax1.set_ylim(0, max(latencies) * 1.32)
    ax1.set_ylabel("CEM-MPC Latency (ms / step, lower is better)")
    ax1.set_title(f"A. Token Efficiency ({tok_red:.1f}% Fewer, {speedup:.1f}x Faster)", pad=10)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: MPC Goal-Pushing Control Success Rate & Final Goal Error
    ax2 = fig.add_subplot(gs[0, 1])
    m_names = ["C-JEPA\n(Masked)", "Unmasked\nObj-JEPA", "Patch-Token\nJEPA"]
    succ = [
        cjepa_mpc["success_rate"] * 100.0,
        unmasked_mpc["success_rate"] * 100.0,
        patch_mpc["success_rate"] * 100.0,
    ]
    dists = [
        cjepa_mpc["mean_final_dist"],
        unmasked_mpc["mean_final_dist"],
        patch_mpc["mean_final_dist"],
    ]
    sb = ax2.bar([0, 1, 2], succ, width=0.50, color=[c_cjepa, c_unmasked, c_patch])
    for bar, s_val, d_val in zip(sb, succ, dists):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            s_val + 2.5,
            f"{s_val:.1f}%\n(err {d_val:.3f})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold" if bar is sb[0] else "normal",
        )
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(m_names, fontsize=9)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Goal-Pushing Success Rate (%)")
    ax2.set_title("B. Closed-Loop Multi-Object MPC Control", pad=10)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: Sample Multi-Object Pushing Trajectories (2x2 inset grid: C-JEPA vs Patch-Token)
    sub_gs = gs[0, 2].subgridspec(2, 2, wspace=0.18, hspace=0.30)
    good_indices = [i for i, t in enumerate(cjepa_traces) if t.success]
    if len(good_indices) < 2:
        good_indices = list(range(min(2, len(cjepa_traces))))
    else:
        good_indices.sort(
            key=lambda i: (patch_traces[i].final_dist - cjepa_traces[i].final_dist), reverse=True
        )
    chosen = good_indices[:2]

    for row_i, task_i in enumerate(chosen):
        for col_i, (trace, label_prefix) in enumerate(
            [(cjepa_traces[task_i], "C-JEPA"), (patch_traces[task_i], "Patch-JEPA")]
        ):
            ax = fig.add_subplot(sub_gs[row_i, col_i])
            ax.set_facecolor("#0F172A")
            ax.set_xlim(0.05, 0.95)
            ax.set_ylim(0.05, 0.95)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])

            ax.scatter(
                trace.goal_pos[0],
                trace.goal_pos[1],
                marker="*",
                s=135,
                color="#38BDF8",
                edgecolors="white",
                linewidths=0.6,
                zorder=5,
            )
            pos_seq = trace.positions  # (T+1, 4, 2)
            for k in range(NUM_OBJECTS):
                col_rgb = OBJECT_COLORS[k]
                lw = 2.0 if k in (0, 2) else 1.0
                alpha = 0.95 if k in (0, 2) else 0.45
                ax.plot(pos_seq[:, k, 0], pos_seq[:, k, 1], color=col_rgb, lw=lw, alpha=alpha)
                ax.scatter(
                    pos_seq[0, k, 0],
                    pos_seq[0, k, 1],
                    s=28,
                    facecolors="none",
                    edgecolors=col_rgb,
                    linewidths=1.2,
                    alpha=alpha,
                )
                ax.scatter(
                    pos_seq[-1, k, 0],
                    pos_seq[-1, k, 1],
                    s=45 if k in (0, 2) else 30,
                    color=col_rgb,
                    edgecolors="white",
                    linewidths=0.5,
                    zorder=4,
                    alpha=alpha,
                )
            status = "PASS" if trace.success else "MISS"
            ax.set_title(
                f"{label_prefix} T{task_i+1} ({status}, d={trace.final_dist:.2f})",
                fontsize=8.3,
                color="#16A34A" if trace.success else "#DC2626",
            )

    fig.text(
        0.79,
        0.935,
        "C. Pushing Trajectories (Red: Striker, Blue: Target, ★: Goal)",
        ha="center",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
    )
    fig.suptitle(
        "C-JEPA (4 Object Tokens) vs. Patch-Token JEPA (64 Patch Tokens): Speed & Multi-Object MPC",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainingConfig(
        seed=42,
        slot_dim=8,
        patch_token_dim=16,
        d_model=32,
        n_layers=1,
        n_heads=4,
        context_len=3,
        rollout_steps=3,
        patch_context_len=2,
        patch_rollout_steps=1,
        slot_epochs=5,
        patch_enc_epochs=4,
        pred_epochs=34,
        patch_pred_epochs=4,
        batch_size=48,
        lr=4.5e-3,
        sigreg_weight=0.004,
        mask_prob=0.50,
    )
    set_seed(cfg.seed)
    env = MultiObjectCollisionEnv()

    print("[1/6] Generating multi-object physics datasets (factual, counterfactual, MPC)...", flush=True)
    t0 = time.perf_counter()
    train_episodes = generate_factual_dataset(env, n_episodes=160, episode_len=12, seed=cfg.seed)
    test_episodes = generate_factual_dataset(env, n_episodes=36, episode_len=12, seed=cfg.seed + 1000)
    cf_queries = generate_counterfactual_benchmark(env, n_per_family=20, seed=cfg.seed + 2000)
    mpc_tasks = generate_goal_push_tasks(
        env, n_tasks=12, context_len=cfg.context_len, max_steps=8, seed=cfg.seed + 3000
    )
    print(
        f"      Data ready in {time.perf_counter() - t0:.2f}s "
        f"(train={len(train_episodes)} eps, test={len(test_episodes)} eps, "
        f"CF={len(cf_queries)} queries, MPC={len(mpc_tasks)} tasks)",
        flush=True,
    )

    print(
        "[2/6] Unsupervised RGB pretraining: ObjectSlotEncoder (4 tokens) & PatchTokenEncoder (64 tokens)...",
        flush=True,
    )
    t0 = time.perf_counter()
    slot_enc, slot_hist = train_slot_encoder(train_episodes, cfg)
    patch_enc, patch_hist = train_patch_encoder(train_episodes, cfg)

    train_slots, _ = encode_episodes_slots(slot_enc, train_episodes)
    test_slots, _ = encode_episodes_slots(slot_enc, test_episodes)
    train_patches = encode_episodes_patches(patch_enc, train_episodes)

    train_pos = np.stack([ep.positions for ep in train_episodes], axis=0)
    test_pos = np.stack([ep.positions for ep in test_episodes], axis=0)
    probe, train_probe_r2 = train_position_probe(train_slots, train_pos)
    with torch.no_grad():
        test_probe_pred = probe(test_slots).numpy()
        test_probe_r2 = compute_r2(test_pos.reshape(-1, 2), test_probe_pred.reshape(-1, 2))
    print(
        f"      Encoders trained in {time.perf_counter() - t0:.2f}s | "
        f"Slot Probe R^2 (train/test): {train_probe_r2:.4f} / {test_probe_r2:.4f}",
        flush=True,
    )

    train_actions = torch.from_numpy(np.stack([ep.actions for ep in train_episodes], axis=0))

    print("[3/6] Training C-JEPA (Object-Masked) vs. Unmasked Object-JEPA vs. Patch-Token JEPA...", flush=True)
    t0 = time.perf_counter()
    cjepa_pred, cjepa_hist = train_object_predictor(
        train_slots, train_actions, cfg, object_masking=True, seed_offset=10
    )
    t_cj = time.perf_counter() - t0

    t1 = time.perf_counter()
    unmasked_pred, unmasked_hist = train_object_predictor(
        train_slots, train_actions, cfg, object_masking=False, seed_offset=20
    )
    t_un = time.perf_counter() - t1

    t2 = time.perf_counter()
    patch_pred, patch_hist_pred = train_patch_predictor(train_patches, train_actions, cfg)
    t_pa = time.perf_counter() - t2
    print(
        f"      Predictors trained: C-JEPA={t_cj:.2f}s, Unmasked={t_un:.2f}s, Patch-JEPA={t_pa:.2f}s",
        flush=True,
    )

    print("[4/6] Evaluating Counterfactual Object-Removal & Collision vs. Free-Motion Prediction...", flush=True)
    cjepa_cf = evaluate_counterfactual_interventions(slot_enc, cjepa_pred, probe, cf_queries)
    unmasked_cf = evaluate_counterfactual_interventions(slot_enc, unmasked_pred, probe, cf_queries)

    cjepa_dyn = evaluate_collision_vs_free(cjepa_pred, probe, test_slots, test_episodes)
    unmasked_dyn = evaluate_collision_vs_free(unmasked_pred, probe, test_slots, test_episodes)

    print(
        f"      CF Outcome Acc  -> C-JEPA: {cjepa_cf['cf_outcome_accuracy']*100:.1f}% "
        f"(Occl: {cjepa_cf['masked_cf_outcome_accuracy']*100:.1f}%) | "
        f"Unmasked: {unmasked_cf['cf_outcome_accuracy']*100:.1f}% "
        f"(Occl: {unmasked_cf['masked_cf_outcome_accuracy']*100:.1f}%)",
        flush=True,
    )
    print(
        f"      CF Disp/Pos R^2 -> C-JEPA: {cjepa_cf['cf_disp_r2']:.4f} / {cjepa_cf['cf_final_pos_r2']:.4f} | "
        f"Unmasked: {unmasked_cf['cf_disp_r2']:.4f} / {unmasked_cf['cf_final_pos_r2']:.4f}",
        flush=True,
    )
    print(
        f"      Masked Disp R^2 -> C-JEPA: {cjepa_dyn['masked_collision_disp_r2']:.4f} "
        f"(RMSE: {cjepa_dyn['masked_collision_pos_rmse']:.4f}) | "
        f"Unmasked: {unmasked_dyn['masked_collision_disp_r2']:.4f} "
        f"(RMSE: {unmasked_dyn['masked_collision_pos_rmse']:.4f})",
        flush=True,
    )
    print(
        f"      Collision RMSE  -> C-JEPA: {cjepa_dyn['collision_pos_rmse']:.4f} | "
        f"Unmasked: {unmasked_dyn['collision_pos_rmse']:.4f}",
        flush=True,
    )

    print("[5/6] Benchmarking Closed-Loop CEM-MPC Goal-Pushing Control & Latency...", flush=True)
    mpc_cfg = MPCConfig(horizon=5, n_candidates=16, n_elite=4, iterations=2, seed=cfg.seed)
    cjepa_planner = ObjectSlotMPCPlanner(slot_enc, cjepa_pred, mpc_cfg)
    unmasked_planner = ObjectSlotMPCPlanner(slot_enc, unmasked_pred, mpc_cfg)
    patch_planner = PatchTokenMPCPlanner(patch_enc, patch_pred, mpc_cfg)

    cjepa_mpc, cjepa_traces = evaluate_mpc_planner(env, cjepa_planner, mpc_tasks, success_tol=0.11, seed=101)
    unmasked_mpc, _ = evaluate_mpc_planner(env, unmasked_planner, mpc_tasks, success_tol=0.11, seed=101)
    patch_mpc, patch_traces = evaluate_mpc_planner(env, patch_planner, mpc_tasks, success_tol=0.11, seed=101)

    token_reduction_pct = (1.0 - cjepa_mpc["tokens_per_frame"] / patch_mpc["tokens_per_frame"]) * 100.0
    mpc_speedup = patch_mpc["mean_latency_ms_per_step"] / max(cjepa_mpc["mean_latency_ms_per_step"], 1e-6)
    print(
        f"      MPC Success     -> C-JEPA: {cjepa_mpc['success_rate']*100:.1f}% "
        f"({cjepa_mpc['mean_latency_ms_per_step']:.1f} ms/step) | "
        f"Unmasked: {unmasked_mpc['success_rate']*100:.1f}% | "
        f"Patch-JEPA: {patch_mpc['success_rate']*100:.1f}% "
        f"({patch_mpc['mean_latency_ms_per_step']:.1f} ms/step, {mpc_speedup:.1f}x slower)",
        flush=True,
    )

    print("[6/6] Saving metrics.json and generating publication plots...", flush=True)
    total_runtime_s = time.perf_counter() - t_start
    metrics = {
        "metadata": {
            "seed": cfg.seed,
            "total_runtime_seconds": round(total_runtime_s, 2),
            "train_episodes": len(train_episodes),
            "test_episodes": len(test_episodes),
            "counterfactual_queries": len(cf_queries),
            "mpc_tasks": len(mpc_tasks),
            "object_tokens_per_frame": NUM_OBJECTS,
            "patch_tokens_per_frame": patch_enc.num_tokens,
            "token_reduction_percent": round(token_reduction_pct, 2),
            "mpc_latency_speedup_x": round(mpc_speedup, 2),
        },
        "slot_encoder": {
            "train_position_probe_r2": round(train_probe_r2, 4),
            "test_position_probe_r2": round(test_probe_r2, 4),
            "final_recon_mse": round(slot_hist["recon_mse"][-1], 5),
            "patch_final_recon_mse": round(patch_hist["recon_mse"][-1], 5),
            "presence_when_present": round(cjepa_cf["slot_presence_when_present"], 4),
            "presence_when_removed": round(cjepa_cf["slot_presence_when_removed"], 4),
        },
        "training_final_losses": {
            "cjepa_pred_mse": round(cjepa_hist["pred_mse"][-1], 5),
            "cjepa_sigreg": round(cjepa_hist["sigreg"][-1], 5),
            "unmasked_pred_mse": round(unmasked_hist["pred_mse"][-1], 5),
            "unmasked_sigreg": round(unmasked_hist["sigreg"][-1], 5),
            "patch_pred_mse": round(patch_hist_pred["pred_mse"][-1], 5),
            "patch_sigreg": round(patch_hist_pred["sigreg"][-1], 5),
        },
        "counterfactual_interventions": {
            "cjepa": cjepa_cf,
            "unmasked_object_jepa": unmasked_cf,
        },
        "dynamics_prediction": {
            "cjepa": cjepa_dyn,
            "unmasked_object_jepa": unmasked_dyn,
        },
        "mpc_control": {
            "cjepa": cjepa_mpc,
            "unmasked_object_jepa": unmasked_mpc,
            "patch_token_jepa": patch_mpc,
        },
    }

    metrics_path = results_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_counterfactual_and_attention(
        cjepa_cf,
        unmasked_cf,
        cjepa_dyn,
        unmasked_dyn,
        results_dir / "counterfactual_interventions.png",
    )
    plot_token_efficiency_and_mpc(
        cjepa_mpc,
        unmasked_mpc,
        patch_mpc,
        cjepa_traces,
        patch_traces,
        results_dir / "token_efficiency_mpc.png",
    )

    print(f"Done in {total_runtime_s:.2f}s! Metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
