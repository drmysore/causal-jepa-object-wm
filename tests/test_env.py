"""Unit tests for MultiObjectCollisionEnv elastic physics, counterfactual removal, and datasets."""

import numpy as np

from cjepa.env import (
    NUM_OBJECTS,
    ArenaState,
    MultiObjectCollisionEnv,
    generate_counterfactual_benchmark,
    generate_factual_dataset,
    generate_goal_push_tasks,
)


def test_head_on_elastic_momentum_transfer() -> None:
    """Striker hitting a stationary passive puck transfers forward momentum cleanly."""
    env = MultiObjectCollisionEnv(damping=1.0, restitution=1.0, action_scale=0.0)
    pos = np.array(
        [[0.25, 0.50], [0.45, 0.50], [0.80, 0.20], [0.80, 0.80]], dtype=np.float32
    )
    vel = np.array(
        [[0.80, 0.00], [0.00, 0.00], [0.00, 0.00], [0.00, 0.00]], dtype=np.float32
    )
    init = ArenaState(positions=pos, velocities=vel, active_mask=np.ones(NUM_OBJECTS, dtype=bool))
    actions = np.zeros((4, 2), dtype=np.float32)
    res = env.rollout(init, actions, render_frames=False)

    assert bool(res.had_collision.any()), "Expected elastic head-on collision"
    assert any((0, 1) in pairs for pairs in res.collision_pairs)
    # In equal-mass 1D elastic collision, object 1 acquires ~all striker momentum
    assert res.velocities[-1, 1, 0] > 0.70
    assert abs(res.velocities[-1, 0, 0]) < 0.10


def test_wall_bounce_and_bounds() -> None:
    """Pucks stay within arena walls and invert velocity on impact."""
    env = MultiObjectCollisionEnv()
    pos = np.array(
        [[0.85, 0.50], [0.25, 0.25], [0.25, 0.75], [0.50, 0.25]], dtype=np.float32
    )
    vel = np.array(
        [[1.00, 0.00], [0.00, 0.00], [0.00, 0.00], [0.00, 0.00]], dtype=np.float32
    )
    env.reset(ArenaState(pos, vel, np.ones(NUM_OBJECTS, dtype=bool)))
    bounced = False
    for _ in range(4):
        frame, st, info = env.step([0.0, 0.0])
        assert frame.shape == (3, 32, 32)
        assert np.all(st.positions >= env.wall_margin - 1e-5)
        assert np.all(st.positions <= 1.0 - env.wall_margin + 1e-5)
        if info.wall_bounced[0]:
            bounced = True
    assert bounced
    assert env.state.velocities[0, 0] < 0.0


def test_counterfactual_object_removal_and_shift() -> None:
    """Removing a relay puck breaks a collision chain and leaves its pixels absent."""
    env = MultiObjectCollisionEnv()
    queries = generate_counterfactual_benchmark(env, n_per_family=2, seed=7)
    assert len(queries) == 6

    relay_q = next(q for q in queries if q.family == "relay_removal")
    assert relay_q.factual_target_moves is True
    assert relay_q.cf_target_moves is False
    assert relay_q.factual.frames.shape[-3:] == (3, 32, 32)
    # Removed object pixels differ from factual frame
    assert float(np.abs(relay_q.factual.frames[0] - relay_q.counterfactual.frames[0]).max()) > 0.3

    blocker_q = next(q for q in queries if q.family == "blocker_removal")
    assert blocker_q.factual_target_moves is False
    assert blocker_q.cf_target_moves is True

    inv_q = next(q for q in queries if q.family == "distractor_invariance")
    assert inv_q.factual_target_moves is True
    assert inv_q.cf_target_moves is True
    assert abs(inv_q.factual_target_disp - inv_q.cf_target_disp) < 1e-4

    # Counterfactual shift changes downstream trajectory
    f_sh, c_sh = env.run_counterfactual_shift(
        relay_q.initial_state, relay_q.actions, shift_idx=1, delta_pos=[0.0, 0.25], render_frames=False
    )
    assert np.linalg.norm(f_sh.positions[-1, 2] - c_sh.positions[-1, 2]) > 0.05


def test_factual_and_goal_push_generators() -> None:
    """Dataset and MPC task generators produce valid shapes and non-overlapping layouts."""
    env = MultiObjectCollisionEnv()
    eps = generate_factual_dataset(env, n_episodes=6, episode_len=8, seed=11)
    assert len(eps) == 6
    assert eps[0].frames.shape == (9, 3, 32, 32)
    assert eps[0].positions.shape == (9, NUM_OBJECTS, 2)

    tasks = generate_goal_push_tasks(env, n_tasks=4, context_len=3, max_steps=6, seed=19)
    assert len(tasks) == 4
    assert tasks[0].goal_frame.shape == (3, 32, 32)
    assert tasks[0].initial_frames.shape == (3, 3, 32, 32)
