"""Unit tests for ObjectSlotMPCPlanner and PatchTokenMPCPlanner."""

import numpy as np
import torch

from cjepa.env import MultiObjectCollisionEnv, generate_goal_push_tasks
from cjepa.model import (
    CausalJEPAPredictor,
    ObjectSlotEncoder,
    PatchTokenEncoder,
    PatchTokenPredictor,
)
from cjepa.planner import (
    MPCConfig,
    ObjectSlotMPCPlanner,
    PatchTokenMPCPlanner,
    evaluate_mpc_planner,
)


def test_object_and_patch_mpc_planners_end_to_end() -> None:
    """Both ObjectSlotMPCPlanner (4 tokens) and PatchTokenMPCPlanner (64 tokens) plan valid actions."""
    torch.manual_seed(0)
    env = MultiObjectCollisionEnv()
    tasks = generate_goal_push_tasks(env, n_tasks=2, context_len=3, max_steps=3, seed=5)
    cfg = MPCConfig(horizon=3, n_candidates=8, n_elite=3, iterations=1, seed=0)

    slot_enc = ObjectSlotEncoder(slot_dim=16)
    slot_pred = CausalJEPAPredictor(slot_dim=16, context_len=3, d_model=32, n_layers=2, n_heads=4)
    obj_planner = ObjectSlotMPCPlanner(slot_enc, slot_pred, cfg)

    patch_enc = PatchTokenEncoder(patch_size=4, token_dim=16)
    patch_pred = PatchTokenPredictor(num_tokens=64, token_dim=16, context_len=2, d_model=32, n_layers=2, n_heads=4)
    patch_planner = PatchTokenMPCPlanner(patch_enc, patch_pred, cfg)

    act_obj, ms_obj = obj_planner.plan(tasks[0].initial_frames, tasks[0].goal_frame, target_idx=2)
    act_pat, ms_pat = patch_planner.plan(tasks[0].initial_frames, tasks[0].goal_frame, target_idx=2)

    assert act_obj.shape == (2,)
    assert act_pat.shape == (2,)
    assert np.all(np.abs(act_obj) <= 1.0 + 1e-6)
    assert np.all(np.abs(act_pat) <= 1.0 + 1e-6)
    assert ms_obj > 0.0 and ms_pat > 0.0

    metrics_obj, traces_obj = evaluate_mpc_planner(env, obj_planner, tasks, success_tol=0.12, seed=1)
    metrics_pat, traces_pat = evaluate_mpc_planner(env, patch_planner, tasks, success_tol=0.12, seed=1)
    assert metrics_obj["tokens_per_frame"] == 4.0
    assert metrics_pat["tokens_per_frame"] == 64.0
    token_reduction = 1.0 - metrics_obj["tokens_per_frame"] / metrics_pat["tokens_per_frame"]
    assert abs(token_reduction - 0.9375) < 1e-6
    assert len(traces_obj) == 2 and len(traces_pat) == 2
    assert traces_obj[0].positions.shape == (4, 4, 2)
    assert traces_pat[0].positions.shape == (4, 4, 2)

