"""Multi-Object Interacting Physics Environment (32x32 RGB) for Causal-JEPA.

Implements a 2D tabletop rigid-body arena with K=4 colored pucks:
  - Object 0 (Red):    Agent-controlled Striker
  - Object 1 (Green):  Passive Relay block
  - Object 2 (Blue):   Passive Target block
  - Object 3 (Amber):  Passive Blocker / Distractor block

Supports:
  1. Factual multi-step rollouts with elastic circle-circle collisions & wall bounces.
  2. Counterfactual / interventional queries (object removal & object shift).
  3. Multi-object goal-pushing control tasks for MPC benchmarking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

NUM_OBJECTS = 4
OBJECT_NAMES = ("striker", "relay", "target", "blocker")

# High-contrast RGB prototypes on a dark slate tabletop
OBJECT_COLORS = np.array(
    [
        [0.95, 0.22, 0.22],  # 0: Red (Striker)
        [0.18, 0.86, 0.30],  # 1: Green (Relay)
        [0.22, 0.48, 0.98],  # 2: Blue (Target)
        [0.96, 0.78, 0.14],  # 3: Amber (Blocker)
    ],
    dtype=np.float32,
)
BG_COLOR = np.array([0.09, 0.11, 0.15], dtype=np.float32)
BORDER_COLOR = np.array([0.04, 0.05, 0.08], dtype=np.float32)


@dataclass
class ArenaState:
    """Full physical state of the 4-object tabletop arena."""

    positions: np.ndarray  # (4, 2) float32 in [0, 1]^2
    velocities: np.ndarray  # (4, 2) float32
    active_mask: np.ndarray  # (4,) bool; False means object is removed

    def copy(self) -> "ArenaState":
        return ArenaState(
            positions=self.positions.copy(),
            velocities=self.velocities.copy(),
            active_mask=self.active_mask.copy(),
        )


@dataclass
class StepInfo:
    """Per-step collision and wall-bounce diagnostics."""

    collision_pairs: List[Tuple[int, int]]
    had_collision: bool
    object_collided: np.ndarray  # (4,) bool
    wall_bounced: np.ndarray  # (4,) bool


@dataclass
class RolloutResult:
    """Complete trajectory of observations, states, and collision events."""

    frames: np.ndarray  # (T+1, 3, H, W) float32
    positions: np.ndarray  # (T+1, 4, 2) float32
    velocities: np.ndarray  # (T+1, 4, 2) float32
    active_masks: np.ndarray  # (T+1, 4) bool
    actions: np.ndarray  # (T, 2) float32
    had_collision: np.ndarray  # (T,) bool
    object_collided: np.ndarray  # (T, 4) bool
    collision_pairs: List[List[Tuple[int, int]]]


@dataclass
class CounterfactualQuery:
    """Paired factual vs. counterfactual object-removal scenario."""

    family: str  # "relay_removal", "blocker_removal", or "distractor_invariance"
    initial_state: ArenaState
    actions: np.ndarray  # (T, 2)
    remove_idx: int
    target_idx: int
    context_len: int
    factual: RolloutResult
    counterfactual: RolloutResult
    factual_target_disp: float
    cf_target_disp: float
    factual_target_moves: bool
    cf_target_moves: bool


@dataclass
class GoalPushTask:
    """Multi-object goal-pushing MPC control task."""

    initial_state: ArenaState
    target_idx: int
    goal_pos: np.ndarray  # (2,) float32
    goal_frame: np.ndarray  # (3, 32, 32) float32
    initial_frames: np.ndarray  # (context_len, 3, 32, 32) float32
    max_steps: int


class MultiObjectCollisionEnv:
    """2D rigid-body multi-object arena rendered to 32x32 RGB frames."""

    def __init__(
        self,
        img_size: int = 32,
        radius: float = 0.082,
        dt: float = 0.06,
        substeps: int = 8,
        damping: float = 0.94,
        restitution: float = 0.95,
        wall_restitution: float = 0.85,
        action_scale: float = 2.8,
        max_speed: float = 1.25,
    ) -> None:
        self.img_size = img_size
        self.radius = radius
        self.dt = dt
        self.substeps = substeps
        self.damping = damping
        self.restitution = restitution
        self.wall_restitution = wall_restitution
        self.action_scale = action_scale
        self.max_speed = max_speed
        self.wall_margin = radius + 0.025

        # Precompute pixel coordinates in [0, 1] for fast anti-aliased rendering
        coords = (np.arange(img_size, dtype=np.float32) + 0.5) / float(img_size)
        self._grid_y, self._grid_x = np.meshgrid(coords, coords, indexing="ij")
        self._px_width = 1.0 / float(img_size)
        self._border_mask = np.zeros((img_size, img_size), dtype=bool)
        self._border_mask[0, :] = True
        self._border_mask[-1, :] = True
        self._border_mask[:, 0] = True
        self._border_mask[:, -1] = True

        self.state: ArenaState = self._make_empty_state()

    def _make_empty_state(self) -> ArenaState:
        return ArenaState(
            positions=np.zeros((NUM_OBJECTS, 2), dtype=np.float32),
            velocities=np.zeros((NUM_OBJECTS, 2), dtype=np.float32),
            active_mask=np.ones((NUM_OBJECTS,), dtype=bool),
        )

    def reset(
        self,
        state: Optional[ArenaState] = None,
        rng: Optional[np.random.Generator] = None,
        active_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, ArenaState]:
        """Reset arena to a specified or randomly sampled non-overlapping state."""
        if state is not None:
            self.state = state.copy()
            return self.render(self.state), self.state.copy()

        if rng is None:
            rng = np.random.default_rng()

        mask = (
            np.ones((NUM_OBJECTS,), dtype=bool)
            if active_mask is None
            else np.asarray(active_mask, dtype=bool).copy()
        )
        positions = np.zeros((NUM_OBJECTS, 2), dtype=np.float32)
        min_sep = 2.0 * self.radius + 0.035
        lo = self.wall_margin + 0.03
        hi = 1.0 - self.wall_margin - 0.03

        for i in range(NUM_OBJECTS):
            for _ in range(200):
                cand = rng.uniform(lo, hi, size=(2,)).astype(np.float32)
                ok = True
                for j in range(i):
                    if np.linalg.norm(cand - positions[j]) < min_sep:
                        ok = False
                        break
                if ok:
                    positions[i] = cand
                    break
            else:
                # Deterministic grid fallback if random placement gets crowded
                grid_pts = np.array(
                    [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]],
                    dtype=np.float32,
                )
                positions[i] = grid_pts[i]

        velocities = np.zeros((NUM_OBJECTS, 2), dtype=np.float32)
        self.state = ArenaState(positions=positions, velocities=velocities, active_mask=mask)
        return self.render(self.state), self.state.copy()

    def step(self, action: Sequence[float]) -> Tuple[np.ndarray, ArenaState, StepInfo]:
        """Advance physics by one macro-step using elastic sub-stepping."""
        _, st, info = self._step_physics(action)
        return self.render(st), st, info

    def render(self, state: Optional[ArenaState] = None) -> np.ndarray:
        """Render state to a (3, H, W) float32 RGB image in [0, 1]."""
        st = self.state if state is None else state
        img = np.empty((self.img_size, self.img_size, 3), dtype=np.float32)
        img[:, :] = BG_COLOR
        img[self._border_mask] = BORDER_COLOR

        for k in range(NUM_OBJECTS):
            if not st.active_mask[k]:
                continue
            cx, cy = float(st.positions[k, 0]), float(st.positions[k, 1])
            dx = self._grid_x - cx
            dy = self._grid_y - cy
            dist = np.sqrt(dx * dx + dy * dy)
            alpha = np.clip((self.radius - dist) / (self._px_width * 1.15) + 0.5, 0.0, 1.0)
            if not np.any(alpha > 0.0):
                continue
            # Slight bright inner highlight for crisp centroid localization
            core = np.clip(1.0 - dist / (self.radius + 1e-6), 0.0, 1.0) ** 2
            color = np.clip(OBJECT_COLORS[k] * (0.90 + 0.22 * core[:, :, None]), 0.0, 1.0)
            a = alpha[:, :, None]
            img = (1.0 - a) * img + a * color

        return np.transpose(img, (2, 0, 1)).astype(np.float32)

    def rollout(
        self,
        initial_state: ArenaState,
        actions: np.ndarray,
        render_frames: bool = True,
    ) -> RolloutResult:
        """Execute a deterministic multi-step rollout from an initial state."""
        actions = np.asarray(actions, dtype=np.float32)
        horizon = len(actions)
        frames = (
            np.zeros((horizon + 1, 3, self.img_size, self.img_size), dtype=np.float32)
            if render_frames
            else np.zeros((0, 3, self.img_size, self.img_size), dtype=np.float32)
        )
        positions = np.zeros((horizon + 1, NUM_OBJECTS, 2), dtype=np.float32)
        velocities = np.zeros((horizon + 1, NUM_OBJECTS, 2), dtype=np.float32)
        active_masks = np.zeros((horizon + 1, NUM_OBJECTS), dtype=bool)
        had_collision = np.zeros((horizon,), dtype=bool)
        object_collided = np.zeros((horizon, NUM_OBJECTS), dtype=bool)
        collision_pairs: List[List[Tuple[int, int]]] = []

        self.state = initial_state.copy()
        st = self.state
        if render_frames:
            frames[0] = self.render(st)
        positions[0] = st.positions
        velocities[0] = st.velocities
        active_masks[0] = st.active_mask

        for t in range(horizon):
            _, st, info = self._step_physics(actions[t])
            if render_frames:
                frames[t + 1] = self.render(st)
            positions[t + 1] = st.positions
            velocities[t + 1] = st.velocities
            active_masks[t + 1] = st.active_mask
            had_collision[t] = info.had_collision
            object_collided[t] = info.object_collided
            collision_pairs.append(info.collision_pairs)

        return RolloutResult(
            frames=frames,
            positions=positions,
            velocities=velocities,
            active_masks=active_masks,
            actions=actions.copy(),
            had_collision=had_collision,
            object_collided=object_collided,
            collision_pairs=collision_pairs,
        )

    def _step_physics(self, action: Sequence[float]) -> Tuple[None, ArenaState, StepInfo]:
        """Advance physics by one macro-step without rendering."""
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        pos = self.state.positions.copy()
        vel = self.state.velocities.copy()
        active = self.state.active_mask.copy()

        sub_dt = self.dt / float(self.substeps)
        sub_damp = float(self.damping) ** (1.0 / float(self.substeps))
        min_dist = 2.0 * self.radius

        collision_pairs_set = set()
        object_collided = np.zeros((NUM_OBJECTS,), dtype=bool)
        wall_bounced = np.zeros((NUM_OBJECTS,), dtype=bool)

        for _ in range(self.substeps):
            if active[0]:
                vel[0] += self.action_scale * act * sub_dt

            vel *= sub_damp
            speeds = np.linalg.norm(vel, axis=-1, keepdims=True)
            over = speeds > self.max_speed
            if np.any(over):
                vel = np.where(over, vel * (self.max_speed / (speeds + 1e-8)), vel)

            for i in range(NUM_OBJECTS):
                if active[i]:
                    pos[i] += vel[i] * sub_dt

            lo = self.wall_margin
            hi = 1.0 - self.wall_margin
            for i in range(NUM_OBJECTS):
                if not active[i]:
                    continue
                for axis in (0, 1):
                    if pos[i, axis] < lo:
                        pos[i, axis] = lo
                        if vel[i, axis] < 0.0:
                            vel[i, axis] = -vel[i, axis] * self.wall_restitution
                            wall_bounced[i] = True
                    elif pos[i, axis] > hi:
                        pos[i, axis] = hi
                        if vel[i, axis] > 0.0:
                            vel[i, axis] = -vel[i, axis] * self.wall_restitution
                            wall_bounced[i] = True

            for i in range(NUM_OBJECTS):
                if not active[i]:
                    continue
                for j in range(i + 1, NUM_OBJECTS):
                    if not active[j]:
                        continue
                    diff = pos[j] - pos[i]
                    dist = float(np.hypot(diff[0], diff[1]))
                    if dist < min_dist:
                        if dist < 1e-6:
                            normal = np.array([1.0, 0.0], dtype=np.float32)
                            dist = 1e-6
                        else:
                            normal = diff / dist

                        overlap = 0.5 * (min_dist - dist)
                        pos[i] -= overlap * normal
                        pos[j] += overlap * normal

                        rel_vel = vel[j] - vel[i]
                        vel_along_normal = float(np.dot(rel_vel, normal))
                        if vel_along_normal < 0.0:
                            impulse = -0.5 * (1.0 + self.restitution) * vel_along_normal
                            vel[i] -= impulse * normal
                            vel[j] += impulse * normal

                        collision_pairs_set.add((i, j))
                        object_collided[i] = True
                        object_collided[j] = True

            pos = np.clip(pos, lo, hi)

        vel[~active] = 0.0
        self.state = ArenaState(positions=pos, velocities=vel, active_mask=active)
        pairs = sorted(collision_pairs_set)
        info = StepInfo(
            collision_pairs=pairs,
            had_collision=len(pairs) > 0,
            object_collided=object_collided,
            wall_bounced=wall_bounced,
        )
        return None, self.state.copy(), info

    def run_counterfactual_removal(
        self,
        initial_state: ArenaState,
        actions: np.ndarray,
        remove_idx: int,
        render_frames: bool = True,
    ) -> Tuple[RolloutResult, RolloutResult]:
        """Run factual rollout vs. counterfactual rollout with object `remove_idx` removed."""
        factual = self.rollout(initial_state, actions, render_frames=render_frames)
        cf_init = initial_state.copy()
        cf_init.active_mask[remove_idx] = False
        cf_init.velocities[remove_idx] = 0.0
        counterfactual = self.rollout(cf_init, actions, render_frames=render_frames)
        return factual, counterfactual

    def run_counterfactual_shift(
        self,
        initial_state: ArenaState,
        actions: np.ndarray,
        shift_idx: int,
        delta_pos: Sequence[float],
        render_frames: bool = True,
    ) -> Tuple[RolloutResult, RolloutResult]:
        """Run factual rollout vs. counterfactual rollout with object `shift_idx` shifted."""
        factual = self.rollout(initial_state, actions, render_frames=render_frames)
        cf_init = initial_state.copy()
        lo, hi = self.wall_margin, 1.0 - self.wall_margin
        cf_init.positions[shift_idx] = np.clip(
            cf_init.positions[shift_idx] + np.asarray(delta_pos, dtype=np.float32),
            lo,
            hi,
        )
        counterfactual = self.rollout(cf_init, actions, render_frames=render_frames)
        return factual, counterfactual


def _valid_layout(positions: np.ndarray, radius: float, margin: float, min_gap: float = 0.015) -> bool:
    """Check all 4 objects are inside bounds and mutually non-overlapping."""
    lo, hi = margin + 0.01, 1.0 - margin - 0.01
    if np.any(positions < lo) or np.any(positions > hi):
        return False
    min_sep = 2.0 * radius + min_gap
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            if np.linalg.norm(positions[i] - positions[j]) < min_sep:
                return False
    return True


def generate_factual_dataset(
    env: MultiObjectCollisionEnv,
    n_episodes: int = 240,
    episode_len: int = 12,
    seed: int = 42,
) -> List[RolloutResult]:
    """Generate purely factual observational rollouts (zero counterfactual pairs).

    Mixes direct pushes, multi-hop billiards shots, and random exploratory motions
    so the dataset contains rich elastic collisions as well as free motion.
    """
    rng = np.random.default_rng(seed)
    episodes: List[RolloutResult] = []
    min_sep = 2.0 * env.radius + 0.025

    for ep in range(n_episodes):
        mode = ep % 10
        actions = np.zeros((episode_len, 2), dtype=np.float32)

        if mode < 4:
            # Mode A (40%): Multi-hop / chain-shot alignment (0 -> k1 -> k2)
            perm = rng.permutation([1, 2, 3])
            k1, k2, k3 = int(perm[0]), int(perm[1]), int(perm[2])
            placed = False
            for _ in range(120):
                center = rng.uniform(0.36, 0.64, size=(2,)).astype(np.float32)
                theta = float(rng.uniform(0.0, 2.0 * np.pi))
                u = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
                perp = np.array([-u[1], u[0]], dtype=np.float32)
                glance = float(rng.uniform(-0.55, 0.55))
                n = np.cos(glance) * u + np.sin(glance) * perp
                d0 = float(rng.uniform(0.18, 0.28))
                d12 = float(rng.uniform(0.19, 0.24))
                p1 = center
                p0 = p1 - (2.0 * env.radius * n + d0 * u)
                p2 = p1 + d12 * n
                p3 = rng.uniform(0.16, 0.84, size=(2,)).astype(np.float32)
                pos = np.zeros((NUM_OBJECTS, 2), dtype=np.float32)
                pos[0], pos[k1], pos[k2], pos[k3] = p0, p1, p2, p3
                if _valid_layout(pos, env.radius, env.wall_margin):
                    vel_init = np.zeros((NUM_OBJECTS, 2), dtype=np.float32)
                    vel_init[0] = float(rng.uniform(0.15, 0.48)) * u
                    init_state = ArenaState(
                        positions=pos,
                        velocities=vel_init,
                        active_mask=np.ones((NUM_OBJECTS,), dtype=bool),
                    )
                    thrust = float(rng.uniform(0.70, 1.0))
                    n_push = int(rng.integers(4, 9))
                    for t in range(episode_len):
                        if t < n_push:
                            noise = rng.normal(0.0, 0.08, size=(2,)).astype(np.float32)
                            actions[t] = np.clip(u * thrust + noise, -1.0, 1.0)
                        else:
                            actions[t] = rng.uniform(-0.6, 0.6, size=(2,)).astype(np.float32)
                    placed = True
                    break
            if not placed:
                _, init_state = env.reset(rng=rng)
                actions = rng.uniform(-1.0, 1.0, size=(episode_len, 2)).astype(np.float32)

        elif mode < 8:
            # Mode B (40%): Directed push toward a random passive object
            _, init_state = env.reset(rng=rng)
            target_k = int(rng.integers(1, NUM_OBJECTS))
            diff = init_state.positions[target_k] - init_state.positions[0]
            direction = diff / (np.linalg.norm(diff) + 1e-6)
            ang = float(rng.uniform(-0.22, 0.22))
            ca, sa = np.cos(ang), np.sin(ang)
            rot_dir = np.array(
                [ca * direction[0] - sa * direction[1], sa * direction[0] + ca * direction[1]],
                dtype=np.float32,
            )
            init_state.velocities[0] = float(rng.uniform(0.0, 0.42)) * rot_dir
            mag = float(rng.uniform(0.70, 1.0))
            switch_t = int(rng.integers(5, 9))
            alt_act = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
            for t in range(episode_len):
                if t < switch_t:
                    actions[t] = np.clip(
                        rot_dir * mag + rng.normal(0.0, 0.10, size=(2,)), -1.0, 1.0
                    ).astype(np.float32)
                else:
                    actions[t] = np.clip(
                        alt_act + rng.normal(0.0, 0.15, size=(2,)), -1.0, 1.0
                    ).astype(np.float32)
        else:
            # Mode C (20%): Smooth exploratory random walk + occasional initial velocity
            _, init_state = env.reset(rng=rng)
            if rng.random() < 0.35:
                init_state.velocities = rng.uniform(-0.25, 0.25, size=(NUM_OBJECTS, 2)).astype(
                    np.float32
                )
            act = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
            for t in range(episode_len):
                act = np.clip(0.75 * act + 0.45 * rng.normal(size=(2,)), -1.0, 1.0).astype(
                    np.float32
                )
                actions[t] = act
                _ = min_sep

        episodes.append(env.rollout(init_state, actions))

    return episodes


def generate_counterfactual_benchmark(
    env: MultiObjectCollisionEnv,
    n_per_family: int = 20,
    context_len: int = 3,
    pred_horizon: int = 6,
    move_threshold: float = 0.055,
    seed: int = 123,
) -> List[CounterfactualQuery]:
    """Generate paired factual vs. object-removal counterfactual queries across 3 families.

    Families (target is always Object 2 = Blue Target):
      1. `relay_removal`:   Striker(0) -> Relay(1) -> Target(2). Removing Relay(1) stops Target(2).
      2. `blocker_removal`: Striker(0) blocked by Blocker(3) before Target(2). Removing Blocker(3) unblocks hit!
      3. `distractor_invariance`: Striker(0) -> Target(2) directly; Blocker(3) is far away. Removing (3) has no effect.

    All collisions occur strictly AFTER the `context_len` initial frames so the model must
    predict the multi-step collision chain (not merely copy post-collision velocities).
    """
    rng = np.random.default_rng(seed)
    total_steps = (context_len - 1) + pred_horizon
    queries: List[CounterfactualQuery] = []

    def _build_family(family: str) -> List[CounterfactualQuery]:
        built: List[CounterfactualQuery] = []
        attempts = 0
        while len(built) < n_per_family and attempts < n_per_family * 120:
            attempts += 1
            theta = float(rng.uniform(0.0, 2.0 * np.pi))
            u = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
            perp = np.array([-u[1], u[0]], dtype=np.float32)
            sign = 1.0 if rng.random() < 0.5 else -1.0

            pos = np.zeros((NUM_OBJECTS, 2), dtype=np.float32)
            vel = np.zeros((NUM_OBJECTS, 2), dtype=np.float32)

            if family == "relay_removal":
                remove_idx = 1
                glance = sign * float(rng.uniform(0.66, 0.84))
                n = np.cos(glance) * u + np.sin(glance) * perp
                p1 = rng.uniform(0.42, 0.58, size=(2,)).astype(np.float32)
                d_travel = float(rng.uniform(0.14, 0.19))
                d12 = float(rng.uniform(0.20, 0.24))
                p0 = p1 - (2.0 * env.radius * n + d_travel * u)
                p2 = p1 + d12 * n
                p3 = rng.uniform(0.15, 0.85, size=(2,)).astype(np.float32)
                if (
                    np.linalg.norm(p3 - p0) < 0.28
                    or np.linalg.norm(p3 - p1) < 0.28
                    or np.linalg.norm(p3 - p2) < 0.28
                ):
                    continue
                pos[0], pos[1], pos[2], pos[3] = p0, p1, p2, p3
                vel[0] = 0.38 * u
                actions = np.tile((0.95 * u).astype(np.float32), (total_steps, 1))

            elif family == "blocker_removal":
                # Blocker(3) sits off-axis in front of Striker(0), deflecting Striker(0)
                # cleanly away from Target(2) while Blocker(3) also flies past Target(2).
                remove_idx = 3
                p3 = rng.uniform(0.40, 0.60, size=(2,)).astype(np.float32)
                d_travel = float(rng.uniform(0.09, 0.13))
                b_off = sign * float(rng.uniform(0.090, 0.120))
                p0_imp = p3 - b_off * perp - np.sqrt(
                    max(1e-4, (2.0 * env.radius) ** 2 - b_off**2)
                ) * u
                p0 = p0_imp - d_travel * u
                # Target(2) sits straight ahead of Striker(0) along u, well separated from p3
                p2 = p0_imp + float(rng.uniform(0.26, 0.30)) * u
                p1 = rng.uniform(0.15, 0.85, size=(2,)).astype(np.float32)
                if (
                    np.linalg.norm(p1 - p0) < 0.26
                    or np.linalg.norm(p1 - p3) < 0.26
                    or np.linalg.norm(p1 - p2) < 0.26
                ):
                    continue
                pos[0], pos[1], pos[2], pos[3] = p0, p1, p2, p3
                vel[0] = 0.52 * u
                actions = np.zeros((total_steps, 2), dtype=np.float32)
                actions[:5] = (0.95 * u).astype(np.float32)

            else:  # distractor_invariance
                remove_idx = 3
                p2 = rng.uniform(0.40, 0.60, size=(2,)).astype(np.float32)
                d02 = float(rng.uniform(0.29, 0.35))
                p0 = p2 - d02 * u
                p1 = rng.uniform(0.15, 0.85, size=(2,)).astype(np.float32)
                p3 = rng.uniform(0.15, 0.85, size=(2,)).astype(np.float32)
                if (
                    np.linalg.norm(p1 - p0) < 0.28
                    or np.linalg.norm(p1 - p2) < 0.28
                    or np.linalg.norm(p3 - p0) < 0.30
                    or np.linalg.norm(p3 - p2) < 0.30
                ):
                    continue
                pos[0], pos[1], pos[2], pos[3] = p0, p1, p2, p3
                vel[0] = 0.24 * u
                actions = np.tile((0.95 * u).astype(np.float32), (total_steps, 1))

            if not _valid_layout(pos, env.radius, env.wall_margin, min_gap=0.015):
                continue

            init_state = ArenaState(
                positions=pos,
                velocities=vel,
                active_mask=np.ones((NUM_OBJECTS,), dtype=bool),
            )
            # Check physics cheaply without rendering first
            factual_p, cf_p = env.run_counterfactual_removal(
                init_state, actions, remove_idx=remove_idx, render_frames=False
            )

            f_ctx_disp = float(
                np.linalg.norm(factual_p.positions[context_len - 1, 2] - factual_p.positions[0, 2])
            )
            c_ctx_disp = float(
                np.linalg.norm(cf_p.positions[context_len - 1, 2] - cf_p.positions[0, 2])
            )
            if f_ctx_disp > 0.008 or c_ctx_disp > 0.008:
                continue

            f_disp = float(np.linalg.norm(factual_p.positions[-1, 2] - factual_p.positions[0, 2]))
            c_disp = float(np.linalg.norm(cf_p.positions[-1, 2] - cf_p.positions[0, 2]))
            f_moves = f_disp > move_threshold
            c_moves = c_disp > move_threshold

            if family == "relay_removal":
                if not (f_moves and not c_moves and f_disp > 0.085 and c_disp < 0.01):
                    continue
            elif family == "blocker_removal":
                if not (not f_moves and c_moves and c_disp > 0.080 and f_disp < 0.015):
                    continue
            else:
                if not (f_moves and c_moves and abs(f_disp - c_disp) < 1e-4 and f_disp > 0.085):
                    continue

            # Render RGB frames only for verified queries
            factual, cf = env.run_counterfactual_removal(
                init_state, actions, remove_idx=remove_idx, render_frames=True
            )
            built.append(
                CounterfactualQuery(
                    family=family,
                    initial_state=init_state,
                    actions=actions,
                    remove_idx=remove_idx,
                    target_idx=2,
                    context_len=context_len,
                    factual=factual,
                    counterfactual=cf,
                    factual_target_disp=f_disp,
                    cf_target_disp=c_disp,
                    factual_target_moves=f_moves,
                    cf_target_moves=c_moves,
                )
            )
        return built

    for fam in ("relay_removal", "blocker_removal", "distractor_invariance"):
        queries.extend(_build_family(fam))
    return queries


def generate_goal_push_tasks(
    env: MultiObjectCollisionEnv,
    n_tasks: int = 24,
    context_len: int = 3,
    max_steps: int = 8,
    seed: int = 777,
) -> List[GoalPushTask]:
    """Generate multi-object goal-pushing control tasks for MPC benchmarking.

    Striker (0) must push Target (2) to `goal_pos` while passive blocks (1, 3) occupy the arena.
    """
    rng = np.random.default_rng(seed)
    tasks: List[GoalPushTask] = []
    attempts = 0

    while len(tasks) < n_tasks and attempts < n_tasks * 60:
        attempts += 1
        p2 = rng.uniform(0.38, 0.62, size=(2,)).astype(np.float32)
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        u = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
        perp = np.array([-u[1], u[0]], dtype=np.float32)

        # Striker starts behind target (with small lateral offset so planner must steer!)
        d_behind = float(rng.uniform(0.20, 0.25))
        lat_off = float(rng.uniform(-0.07, 0.07))
        p0 = p2 - d_behind * u + lat_off * perp
        goal_dist = float(rng.uniform(0.14, 0.22))
        goal_pos = p2 + goal_dist * u

        lo, hi = env.wall_margin + 0.04, 1.0 - env.wall_margin - 0.04
        if np.any(goal_pos < lo) or np.any(goal_pos > hi):
            continue

        # Place passive blocks 1 and 3 away from the direct push corridor
        p1 = rng.uniform(0.16, 0.84, size=(2,)).astype(np.float32)
        p3 = rng.uniform(0.16, 0.84, size=(2,)).astype(np.float32)
        pos = np.stack([p0, p1, p2, p3], axis=0).astype(np.float32)
        if not _valid_layout(pos, env.radius, env.wall_margin, min_gap=0.025):
            continue
        if (
            np.linalg.norm(p1 - goal_pos) < 0.22
            or np.linalg.norm(p3 - goal_pos) < 0.22
            or np.linalg.norm(p1 - p0) < 0.24
            or np.linalg.norm(p3 - p0) < 0.24
        ):
            continue

        init_state = ArenaState(
            positions=pos,
            velocities=np.zeros((NUM_OBJECTS, 2), dtype=np.float32),
            active_mask=np.ones((NUM_OBJECTS,), dtype=bool),
        )
        # Goal frame shows target block at goal_pos (other blocks stationary at initial pos)
        goal_state = init_state.copy()
        goal_state.positions[2] = goal_pos
        goal_frame = env.render(goal_state)

        # Repeat initial frame context_len times (objects start at rest)
        init_frame = env.render(init_state)
        initial_frames = np.repeat(init_frame[None, ...], context_len, axis=0)

        tasks.append(
            GoalPushTask(
                initial_state=init_state,
                target_idx=2,
                goal_pos=goal_pos,
                goal_frame=goal_frame,
                initial_frames=initial_frames,
                max_steps=max_steps,
            )
        )

    return tasks
