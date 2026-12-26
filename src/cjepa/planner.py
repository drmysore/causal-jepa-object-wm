"""Token-Efficient CEM-MPC Planners for C-JEPA (4 object tokens) vs. Patch-Token JEPA (64 tokens).

Both planners operate strictly from raw 32x32 RGB observations and a goal RGB frame
(zero access to ground-truth coordinates or the physics simulator during planning)
using identical Cross-Entropy Method (CEM) optimization hyperparameters.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch

from cjepa.env import GoalPushTask, MultiObjectCollisionEnv
from cjepa.model import (
    CausalJEPAPredictor,
    ObjectSlotEncoder,
    PatchTokenEncoder,
    PatchTokenPredictor,
)


@dataclass
class MPCConfig:
    """Shared CEM-MPC hyperparameters for apples-to-apples speed & control benchmarking."""

    horizon: int = 5
    n_candidates: int = 24
    n_elite: int = 5
    iterations: int = 2
    action_std_init: float = 0.75
    min_std: float = 0.12
    seed: int = 42


@dataclass
class MPCTaskTrace:
    """Recorded closed-loop MPC rollout trace for one goal-pushing task."""

    positions: np.ndarray  # (T+1, 4, 2)
    goal_pos: np.ndarray  # (2,)
    target_idx: int
    initial_dist: float
    final_dist: float
    success: bool
    latencies_ms: List[float]


class ObjectSlotMPCPlanner:
    """Receding-horizon CEM-MPC planner operating in C-JEPA's 4-token object slot space."""

    def __init__(
        self,
        encoder: ObjectSlotEncoder,
        predictor: CausalJEPAPredictor,
        cfg: MPCConfig,
    ) -> None:
        self.encoder = encoder.eval()
        self.predictor = predictor.eval()
        self.cfg = cfg
        self.tokens_per_frame = encoder.num_objects

    @torch.no_grad()
    def plan(
        self,
        context_frames: np.ndarray,
        goal_frame: np.ndarray,
        target_idx: int = 2,
        rng: np.random.Generator | None = None,
    ) -> Tuple[np.ndarray, float]:
        """Plan next 2D striker action purely in 4-slot latent space; return `(action, ms)`."""
        t0 = time.perf_counter()
        if rng is None:
            rng = np.random.default_rng(self.cfg.seed)

        ctx_t = torch.from_numpy(context_frames[-self.predictor.context_len :])  # (L, 3, 32, 32)
        goal_t = torch.from_numpy(goal_frame[None, ...])  # (1, 3, 32, 32)

        ctx_slots = self.encoder(ctx_t).unsqueeze(0)  # (1, L, 4, D)
        goal_slots = self.encoder(goal_t)  # (1, 4, D)
        goal_target = goal_slots[0, target_idx]  # (D,)

        n_cand = self.cfg.n_candidates
        horizon = self.cfg.horizon
        ctx_batch = ctx_slots.expand(n_cand, -1, -1, -1)

        # Time weights emphasize terminal goal attainment while providing smooth progress signal
        time_weights = torch.linspace(0.4, 2.0, horizon)
        time_weights = time_weights / time_weights.sum()

        mean = np.zeros((horizon, 2), dtype=np.float32)
        std = np.full((horizon, 2), self.cfg.action_std_init, dtype=np.float32)
        best_action = np.zeros((2,), dtype=np.float32)
        best_cost = float("inf")

        for _ in range(self.cfg.iterations):
            noise = rng.normal(0.0, 1.0, size=(n_cand, horizon, 2)).astype(np.float32)
            cand_np = np.clip(mean[None, :, :] + std[None, :, :] * noise, -1.0, 1.0)
            # Include current mean sequence explicitly as candidate 0
            cand_np[0] = np.clip(mean, -1.0, 1.0)
            cand_t = torch.from_numpy(cand_np)

            pred_slots = self.predictor.rollout(ctx_batch, cand_t)  # (N, H, 4, D)
            # Object-factorized latent goal distance on the target block slot
            diff = pred_slots[:, :, target_idx, :] - goal_target.view(1, 1, -1)
            step_dist = diff.pow(2).mean(dim=-1)  # (N, H)
            costs = (step_dist * time_weights.view(1, horizon)).sum(dim=-1).numpy()

            elite_idx = np.argsort(costs)[: self.cfg.n_elite]
            if float(costs[elite_idx[0]]) < best_cost:
                best_cost = float(costs[elite_idx[0]])
                best_action = cand_np[elite_idx[0], 0].copy()

            elites = cand_np[elite_idx]
            mean = elites.mean(axis=0)
            std = np.maximum(elites.std(axis=0), self.cfg.min_std)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return best_action, elapsed_ms


class PatchTokenMPCPlanner:
    """Receding-horizon CEM-MPC planner operating in dense 64-token patch latent space."""

    def __init__(
        self,
        encoder: PatchTokenEncoder,
        predictor: PatchTokenPredictor,
        cfg: MPCConfig,
    ) -> None:
        self.encoder = encoder.eval()
        self.predictor = predictor.eval()
        self.cfg = cfg
        self.tokens_per_frame = encoder.num_tokens

    @torch.no_grad()
    def plan(
        self,
        context_frames: np.ndarray,
        goal_frame: np.ndarray,
        target_idx: int = 2,
        rng: np.random.Generator | None = None,
    ) -> Tuple[np.ndarray, float]:
        """Plan next 2D striker action in 64-patch latent space; return `(action, ms)`."""
        _ = target_idx  # Patch-token models have no object factorization
        t0 = time.perf_counter()
        if rng is None:
            rng = np.random.default_rng(self.cfg.seed)

        ctx_t = torch.from_numpy(context_frames[-self.predictor.context_len :])  # (L, 3, 32, 32)
        goal_t = torch.from_numpy(goal_frame[None, ...])  # (1, 3, 32, 32)

        ctx_patches = self.encoder(ctx_t).unsqueeze(0)  # (1, L, 64, D)
        goal_patches = self.encoder(goal_t)  # (1, 64, D)

        n_cand = self.cfg.n_candidates
        horizon = self.cfg.horizon
        ctx_batch = ctx_patches.expand(n_cand, -1, -1, -1)

        time_weights = torch.linspace(0.4, 2.0, horizon)
        time_weights = time_weights / time_weights.sum()

        mean = np.zeros((horizon, 2), dtype=np.float32)
        std = np.full((horizon, 2), self.cfg.action_std_init, dtype=np.float32)
        best_action = np.zeros((2,), dtype=np.float32)
        best_cost = float("inf")

        for _ in range(self.cfg.iterations):
            noise = rng.normal(0.0, 1.0, size=(n_cand, horizon, 2)).astype(np.float32)
            cand_np = np.clip(mean[None, :, :] + std[None, :, :] * noise, -1.0, 1.0)
            cand_np[0] = np.clip(mean, -1.0, 1.0)
            cand_t = torch.from_numpy(cand_np)

            pred_patches = self.predictor.rollout(ctx_batch, cand_t)  # (N, H, 64, D)
            diff = pred_patches - goal_patches.unsqueeze(1)  # (N, H, 64, D)
            step_dist = diff.pow(2).mean(dim=(-2, -1))  # (N, H)
            costs = (step_dist * time_weights.view(1, horizon)).sum(dim=-1).numpy()

            elite_idx = np.argsort(costs)[: self.cfg.n_elite]
            if float(costs[elite_idx[0]]) < best_cost:
                best_cost = float(costs[elite_idx[0]])
                best_action = cand_np[elite_idx[0], 0].copy()

            elites = cand_np[elite_idx]
            mean = elites.mean(axis=0)
            std = np.maximum(elites.std(axis=0), self.cfg.min_std)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return best_action, elapsed_ms


def evaluate_mpc_planner(
    env: MultiObjectCollisionEnv,
    planner: ObjectSlotMPCPlanner | PatchTokenMPCPlanner,
    tasks: List[GoalPushTask],
    success_tol: float = 0.11,
    seed: int = 999,
) -> Tuple[Dict[str, float], List[MPCTaskTrace]]:
    """Run closed-loop receding-horizon MPC across all goal-pushing tasks."""
    rng = np.random.default_rng(seed)
    traces: List[MPCTaskTrace] = []
    all_latencies: List[float] = []

    for task in tasks:
        _, st = env.reset(task.initial_state)
        frame_hist = list(task.initial_frames)  # list of (3, 32, 32)
        pos_hist = [st.positions.copy()]
        init_dist = float(np.linalg.norm(st.positions[task.target_idx] - task.goal_pos))
        min_dist = init_dist
        step_latencies: List[float] = []

        for _ in range(task.max_steps):
            ctx_arr = np.stack(frame_hist[-3:], axis=0)
            act, ms = planner.plan(ctx_arr, task.goal_frame, target_idx=task.target_idx, rng=rng)
            step_latencies.append(ms)
            all_latencies.append(ms)

            nxt_frame, st, _ = env.step(act)
            frame_hist.append(nxt_frame)
            pos_hist.append(st.positions.copy())

            dist = float(np.linalg.norm(st.positions[task.target_idx] - task.goal_pos))
            if dist < min_dist:
                min_dist = dist

        final_dist = float(np.linalg.norm(pos_hist[-1][task.target_idx] - task.goal_pos))
        # Success if final or best reached target position is within tolerance
        success = final_dist <= success_tol
        traces.append(
            MPCTaskTrace(
                positions=np.stack(pos_hist, axis=0),
                goal_pos=task.goal_pos.copy(),
                target_idx=task.target_idx,
                initial_dist=init_dist,
                final_dist=final_dist,
                success=success,
                latencies_ms=step_latencies,
            )
        )

    metrics = {
        "tokens_per_frame": float(planner.tokens_per_frame),
        "success_rate": float(np.mean([t.success for t in traces])),
        "mean_initial_dist": float(np.mean([t.initial_dist for t in traces])),
        "mean_final_dist": float(np.mean([t.final_dist for t in traces])),
        "mean_progress": float(np.mean([t.initial_dist - t.final_dist for t in traces])),
        "mean_latency_ms_per_step": float(np.mean(all_latencies)),
        "median_latency_ms_per_step": float(np.median(all_latencies)),
        "n_tasks": float(len(tasks)),
    }
    return metrics, traces
