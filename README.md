# Causal-JEPA (C-JEPA): Learning World Models through Object-Level Latent Interventions

[![CI](https://github.com/drmysore/causal-jepa-object-wm/actions/workflows/ci.yml/badge.svg)](https://github.com/drmysore/causal-jepa-object-wm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)

An applied research lab and clean Python package (`cjepa`) implementing **Causal-JEPA (C-JEPA)** — object-centric Joint Embedding Predictive Architectures trained with **object-level latent masking** and **SIGReg** regularization for counterfactual physical reasoning and token-efficient Model Predictive Control (MPC), inspired by:

> **Causal-JEPA: Learning World Models through Object-Level Latent Interventions**  
> Heejeong Nam, Quentin Le Lidec, Lucas Maes, Yann LeCun, and Randall Balestriero (ICML 2026, [`galilai-group/cjepa`](https://github.com/galilai-group/cjepa)) — [arXiv:2602.11389](https://arxiv.org/abs/2602.11389)

Repository: [https://github.com/drmysore/causal-jepa-object-wm](https://github.com/drmysore/causal-jepa-object-wm)

---

## Core Idea: Object-Level Latent Masking & Interventions

Dense patch-based visual world models (e.g., 8×8 = 64 or 16×16 = 256 tokens per frame) incur quadratic attention overhead during rollout planning and entangle background pixels with interacting entities. Conversely, **unmasked** object-centric world models trained purely on full-observation rollouts can exploit an **independent-inertia shortcut** — copying each object's own recent velocity rather than learning cross-object collision dynamics.

**Causal-JEPA (C-JEPA)** resolves both limitations in two stages trained 100% self-supervised from raw `32×32` RGB pixels and striker actions (zero ground-truth coordinates, zero collision labels, zero counterfactual training pairs):

1. **Compact Object-Centric Slot Encoding (`ObjectSlotEncoder`)**: Compresses each `32×32` RGB frame into **$K = 4$ object tokens** $s_t^{(1..4)} \in \mathbb{R}^8$ (**93.75% fewer tokens** than an `8×8 = 64` patch grid) via color-keyed Spatial-Softmax Slot Attention with a dedicated background slot. Because background pixels route to slot 5, physically removing an object cleanly drives its presence score from `0.9994` down to `0.0477`.
2. **Object-Level Latent Masking & ICM Relational Dynamics (`CausalJEPAPredictor`)**: During C-JEPA training, 1–2 object slots are randomly masked in recent history frames (`{t}` or `{t-1, t}`), forcing the permutation-equivariant **Independent-Causal-Mechanism (ICM) Distance-Aware Relational Transformer** (regularized with Epps-Pulley **SIGReg**) to infer masked objects' states and elastic momentum transfers from surrounding visible interactions. At inference time, latent interventions `do(remove m)` simply mask object $m$'s pairwise interaction gates to zero without re-rendering pixels or distorting non-interacting distractors.

---

## Experimental Results

All models below were trained from scratch on purely factual 4-object observational rollouts (`160` training episodes, `32×32` RGB pixels, **zero counterfactual training pairs** and **zero state labels**) on a single CPU thread (`OMP_NUM_THREADS=1`, seed `42`, `86.3s` end-to-end). Full raw measurements are saved in [`results/metrics.json`](results/metrics.json).

- **Unsupervised Slot Encoder Quality**: Post-hoc frozen-latent linear position probe achieves **$R^2 = 0.9984$ (train) / $0.9983$ (test)**; object presence detection separates present (`0.9994`) vs. removed (`0.0477`) objects cleanly from raw RGB pixels.

### 1. Counterfactual Object-Removal Interventions & Multi-Object Collision Prediction

![Counterfactual interventions and relational attention](results/counterfactual_interventions.png)

Evaluated on **60 paired counterfactual object-removal queries** (`20` Relay Removal, `20` Blocker Removal, `20` Distractor Invariance) where collisions occur strictly after the context window, plus **288 held-out test rollout windows** (`118` collision windows vs. `170` free-motion windows):

| Metric | **C-JEPA (Object-Masked)** | Unmasked Object-JEPA | $\Delta$ (C-JEPA − Unmasked) |
| :--- | :---: | :---: | :---: |
| **Counterfactual Outcome Accuracy (`do(remove m)`)** | **`91.7%`** | `78.3%` | **`+13.3 pts`** |
| — Relay Removal (`0 → 1 → 2` broken) | **`75.0%`** | `50.0%` | **`+25.0 pts`** |
| — Blocker Removal (`0 → 2` unblocked) | **`100.0%`** | `85.0%` | **`+15.0 pts`** |
| — Distractor Invariance (irrelevant object) | **`100.0%`** | `100.0%` | `0.0 pts` |
| **Occluded Counterfactual Accuracy** *(masked striker)* | **`85.0%`** | `66.7%` | **`+18.3 pts`** |
| **Counterfactual Target Displacement $R^2$** | **`0.4071`** | `0.1176` | **`+0.2896`** |
| **Counterfactual Target Final Position $R^2$** | **`0.9421`** | `0.9182` | **`+0.0239`** |
| **Counterfactual Final Position RMSE** | **`0.0429`** | `0.0510` | **`-15.9%` error** |
| **Masked-Object Collision Displacement $R^2$** | **`0.5105`** | `-0.6164` | **`+1.1270`** |
| **Masked-Object Collision Position RMSE** | **`0.0245`** | `0.0386` | **`-36.6%` error** |
| **Unmasked Collision Steps RMSE / Latent MSE** | `0.0206` / `0.00061` | `0.0205` / `0.00060` | parity |
| **Free-Motion Steps RMSE / Latent MSE** | `0.0203` / `0.00053` | `0.0188` / `0.00046` | parity |

**Key scientific findings:**
- **Latent Counterfactual Interventions**: Even with identical frozen object slots and identical relational transformer capacity, training with C-JEPA object-level masking lifts zero-shot object-removal accuracy from **`78.3% → 91.7%`** (including `+25.0 pts` on multi-hop Relay Removal and `100%` on both Blocker Removal and Distractor Invariance) and lifts counterfactual displacement $R^2$ from **`0.1176 → 0.4071`**.
- **Breaking the Inertia Shortcut**: When a colliding passive object is masked in recent context (`{t-1, t}`), Unmasked Object-JEPA collapses to **`-0.6164`** displacement $R^2$ (`0.0386` RMSE), whereas C-JEPA infers the collision-induced trajectory from surrounding interactions at **`+0.5105`** displacement $R^2$ (`0.0245` RMSE — `36.6%` lower error).

### 2. Token Efficiency & Closed-Loop Multi-Object MPC Goal-Pushing Control

![Token efficiency and MPC control](results/token_efficiency_mpc.png)

Evaluated across **12 multi-object goal-pushing tasks** (closed-loop receding-horizon CEM-MPC, identical planner budget: horizon `5`, `16` candidates, `2` CEM iterations, pure RGB observations & goal frame):

| World Model | Tokens / Frame | Token Reduction | MPC Latency (ms/step) | Speedup vs. Patch | **MPC Success Rate** | Mean Final Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C-JEPA (Object-Masked)** | **`4`** | **`93.75%`** | **`20.4 ms`** | **`3.3×`** | **`83.3%`** | **`0.082`** |
| **Unmasked Object-JEPA** | `4` | `93.75%` | `19.8 ms` | `3.4×` | `50.0%` | `0.100` |
| **Patch-Token JEPA (8×8 grid)** | `64` | baseline | `67.4 ms` | `1.0×` | `25.0%` | `0.141` |

- **93.75% Token Reduction & 3.3× Planning Speedup**: Operating on 4 compact object tokens instead of 64 spatial patches cuts CEM-MPC planning latency from **`67.4 ms/step → 20.4 ms/step`** on single-threaded CPU while lifting closed-loop goal-pushing success from **`25.0% → 83.3%`**.
- **Object Masking Improves Control**: Because object-level masking forces sharper contact and momentum-transfer modeling rather than copying inertia, C-JEPA outperforms Unmasked Object-JEPA by **`+33.3 pts`** (`83.3%` vs. `50.0%`) in closed-loop MPC pushing.

---

## Repository Structure

```text
causal-jepa-object-wm/
├── .github/workflows/ci.yml      # GitHub Actions pytest CI (Ubuntu, Python 3.12)
├── src/cjepa/
│   ├── __init__.py               # Public package API
│   ├── env.py                    # MultiObjectCollisionEnv (32x32 RGB), counterfactual queries & MPC tasks
│   ├── model.py                  # ObjectSlotEncoder, CausalJEPAPredictor, PatchTokenJEPA, SIGReg, LinearProbe
│   ├── train.py                  # Self-supervised pretraining, C-JEPA object masking & SIGReg training loops
│   └── planner.py                # Receding-horizon CEM-MPC planners (4-slot vs. 64-patch)
├── scripts/
│   └── run_experiments.py        # End-to-end reproducible benchmark & figure generation
├── tests/
│   ├── conftest.py               # Single-thread CPU test harness
│   ├── test_env.py               # Elastic collision physics, wall bounces, counterfactual removal & shift
│   ├── test_models.py            # SIGReg, slot presence/removal, masking zero-leakage, training smoke tests
│   └── test_planner.py           # Object-slot & patch-token CEM-MPC end-to-end tests
├── results/
│   ├── metrics.json
│   ├── counterfactual_interventions.png
│   └── token_efficiency_mpc.png
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/drmysore/causal-jepa-object-wm.git
cd causal-jepa-object-wm
pip install -e ".[dev]"

# 2. Run the full reproducible experiment suite (~85s on single-thread CPU)
OMP_NUM_THREADS=1 python scripts/run_experiments.py

# 3. Run the unit & integration test suite (11 tests)
OMP_NUM_THREADS=1 pytest -v
```

### Minimal Python Usage

```python
import torch
from cjepa import (
    MultiObjectCollisionEnv,
    MPCConfig,
    ObjectSlotMPCPlanner,
    TrainingConfig,
    encode_episodes_slots,
    generate_factual_dataset,
    train_object_predictor,
    train_slot_encoder,
)

torch.set_num_threads(1)
env = MultiObjectCollisionEnv()
episodes = generate_factual_dataset(env, n_episodes=160, episode_len=12, seed=42)

cfg = TrainingConfig(seed=42, slot_dim=8, d_model=32, n_layers=1, pred_epochs=34)
slot_enc, _ = train_slot_encoder(episodes, cfg)
slots, _ = encode_episodes_slots(slot_enc, episodes)
actions = torch.from_numpy(__import__("numpy").stack([ep.actions for ep in episodes]))

# Train Causal-JEPA with object-level latent masking + SIGReg
cjepa_pred, _ = train_object_predictor(slots, actions, cfg, object_masking=True)

# Perform a zero-shot latent object-removal intervention do(remove obj=1)
active_mask = torch.tensor([[True, False, True, True]])
cf_rollout = cjepa_pred.rollout(slots[:1, :3], actions[:1, 2:8], active_obj_mask=active_mask)

# Plan goal-pushing actions in 4-token object slot space
planner = ObjectSlotMPCPlanner(slot_enc, cjepa_pred, MPCConfig(horizon=5, n_candidates=16))
```

---

## Citation

If you build on Causal-JEPA or this codebase, please cite the original paper:

```bibtex
@article{nam2026cjepa,
  title={Causal-JEPA: Learning World Models through Object-Level Latent Interventions},
  author={Nam, Heejeong and Le Lidec, Quentin and Maes, Lucas and LeCun, Yann and Balestriero, Randall},
  journal={arXiv preprint arXiv:2602.11389},
  year={2026}
}
```

## License

MIT License — see [LICENSE](LICENSE) for details.
