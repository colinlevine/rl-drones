# rl-drones

**RL environment for autonomous drone racing (January 2026 archive)**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Status: Archived](https://img.shields.io/badge/status-archived%20(Jan%202026)-lightgrey.svg)](#)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](#license)

> [!NOTE]
> **Archive Notice:** Active research and development on this project concluded in **January 2026** (GPU-batched quadrotor simulator, mHC PPO policies, and V2 hybrid perception pipeline). December 2026 commits are archival cleanup for public showcase: fixing a pre-existing `EProPnP` Y-axis sign bug in Phase 1 perception and retraining `best_model_v2.pt`, repairing unit tests and checkpoint loading, and generating demo GIFs. All RL policy checkpoints remain untouched from January 2026, and no further active development is planned.

---

## Demo Showcase

### Simulator RL Policies (mHC-PPO)

<p align="center">
  <img src="assets/sim/circle.gif" alt="Circle track mHC-PPO rollout" width="680" /><br />
  <strong>Circle Track</strong> (<code>ppo_sim_circle.zip</code>)<br />
  <sub>36.0 ± 0.0 gates / 20s · 15.4 m/s mean (29.3 m/s peak) · 100% survival · 1.0× real time @ 25 fps</sub>
</p>

<p align="center">
  <img src="assets/sim/split_s.gif" alt="Split-S track mHC-PPO rollout" width="680" /><br />
  <strong>Split-S Track</strong> (<code>ppo_sim_split_s.zip</code>)<br />
  <sub>36.9 ± 0.3 gates / 20s · 13.0 m/s mean (26.2 m/s peak) · 100% survival · 1.0× real time @ 25 fps</sub>
</p>

*Note: Simulator RL policies operate directly on the ground-truth 150D physics state (no vision model in the loop). Each demo pairs the 3D track view with a stabilized, velocity-aligned chase camera for visualization.*

### Real-Footage Gate Perception (ConvNeXt-Nano + EPro-PnP)

<p align="center">
  <img src="assets/perception/tii_gate_detection.gif" alt="Real TII Racing gate corner detection and depth estimation" width="440" /><br />
  <strong>TII Racing <code>flight-05p-ellipse</code> (4-gate lap, 1.0× real time)</strong><br />
  <sub>Retrained ConvNeXt-Nano (384×384) + CornerHead + differentiable EPro-PnP · 21.7 px RMSE &amp; 0.9985 mean confidence over 7,473 held-out frames</sub>
</p>

---

## Architecture Overview

`rl-drones` unifies a MonoRace-inspired GPU physics simulator, a V2 visual perception pipeline, and a Manifold-constrained Hyper-Connection (mHC) control policy around a single **150D hybrid state interface**:

```text
  Real / DCL Camera (384x384)                        GPU-Batched Quadrotor Sim
              │                                      (8,192 parallel envs)
              ▼                                                │
     ┌─────────────────┐                                       │
     │  ConvNeXt-Nano  │  7x7 kernels, [B, 640, 12, 12]        │
     └────────┬────────┘                                       │
      ┌───────┴───────┐                                        │
      ▼               ▼                                        │
┌───────────┐   ┌───────────┐                                  │
│CornerHead │   │LatentHead │                                  │
│ 4x(xy, σ) │   │128D VICReg│                                  │
└─────┬─────┘   └─────┬─────┘                                  │
      ▼               │                                        │
┌───────────┐         │                                        │
│ EPro-PnP  │         │                                        │
│ 6-DoF + σ │         │                                        │
└─────┬─────┘         │                                        │
      └───────┬───────┘                                        │
              ▼                                                ▼
   ┌──────────────────────────────────────────────────────────────┐
   │                   Shared 150D Hybrid State                   │
   │  gate_pose(6) + cov(6) + corner_conf(4) + vel(6) + ctx(128)  │
   └──────────────────────────────┬───────────────────────────────┘
                                  ▼
   ┌──────────────────────────────────────────────────────────────┐
   │      mHC Policy Network (4 streams x 64D x 3 layers)         │
   │   Fixed 3-iter log-space Sinkhorn-Knopp doubly stochastic    │
   └──────────────────────────────┬───────────────────────────────┘
                                  ▼
               4D Continuous Action: [thrust, yaw, pitch, roll]
```

### Core Pillars

1. **GPU-Batched Quadrotor Racing Simulator** ([`rl_drones/sim/`](rl_drones/sim/README.md))
   - MonoRace-style batched PyTorch quadrotor dynamics (`~50k` PPO training steps/sec at 8,192 envs; `~670k–1.7M` raw `env.step()` steps/sec).
   - 7 track layouts (`circle`, `oval`, `figure8`, `split_s`, `drl`, `straight`, `random`), shared 150D hybrid state format, and a 5-component Swift-inspired reward (gate pass `+50`, progress toward gate, velocity alignment, crash `-50`, and action smoothness).
2. **mHC Policy Network** ([`rl_drones/rl/mhc_policy.py`](rl_drones/rl/mhc_policy.py), [`rl_drones/rl/custom_policy.py`](rl_drones/rl/custom_policy.py))
   - Novel adaptation of DeepSeek's Manifold-constrained Hyper-Connections ([arXiv:2512.24880](https://arxiv.org/abs/2512.24880)) to continuous-control RL: 4 parallel 64D streams × 3 layers with fixed 3-iteration Sinkhorn-Knopp projection onto the Birkhoff polytope (doubly stochastic stream mixing, pure GPU ops).
   - Shared across Behavioral Cloning and SB3 PPO (`mHCActorCriticPolicy`), running at **`0.137 ms`** mean / **`0.146 ms`** P99 compiled on an RTX 5070 (**16.8×** faster than uncompiled).
3. **V2 Hybrid Perception Pipeline** ([`rl_drones/models/perception_v2.py`](rl_drones/models/perception_v2.py))
   - ConvNeXt-Nano (384×384) feeding a 4-corner soft-argmax heatmap head (`corner_head.py`), differentiable EPro-PnP 6-DoF pose solver (`epro_pnp.py`), and 128D VICReg-regularized latent context head (`latent_head.py`).
   - Also supports live DCL screen-capture control via [`rl_drones/rl/env.py`](rl_drones/rl/env.py) and [`rl_drones/rl/SETUP.md`](rl_drones/rl/SETUP.md).

---

## Verified Evaluation Results & Key Findings

### 1. Multi-Track Simulator RL (`mHCActorCriticPolicy`)

Deterministic evaluation across **10 episodes × 1,000 steps (20.0 s @ 50 Hz)** per checkpoint/track (`seed=42`, `domain_rand=False`):

| Policy Checkpoint | Eval Track | Training Stage | Gates / 20s (Mean ± Std) | Mean Speed | Peak Speed | Survival |
|---|---|---|---:|---:|---:|---:|
| `ppo_sim_circle.zip` | `circle` (8 gates/lap) | Stage 1 (100M) | **36.0 ± 0.0** | 15.4 m/s | 29.3 m/s | **100%** |
| `ppo_sim_figure8.zip` | `figure8` (8 gates/lap) | Stage 2 (200M) | **22.1 ± 0.5** | 13.0 m/s | 30.0 m/s | **100%** |
| `ppo_sim_split_s.zip` | `split_s` (6 gates/lap) | Stage 3 (300M) | **36.9 ± 0.3** | 13.0 m/s | 26.2 m/s | **100%** |
| `ppo_sim_oval.zip` | `oval` (4 gates/lap) | Stage 4 (400M) | **22.1 ± 0.3** | 18.9 m/s | 30.0 m/s | **100%** |
| `ppo_sim_circle.zip` | `drl` *(zero-shot unseen, 12/lap)* | Stage 1 (100M) | 6.4 ± 3.1 *(up to 9/12)* | 15.2 m/s | 29.1 m/s | 0% |
| `final (random)` | `random` | Stage 5 (500M) | 0.8 ± 1.4 | 14.8 m/s | 30.0 m/s | 0% |

> [!IMPORTANT]
> **Key RL Finding — Catastrophic Forgetting in Sequential Curriculum Training:**
> Training sequentially across 5 stages (`circle → figure8 → split_s → oval → random`, 100M steps per stage, 7.3 hrs total on RTX 4070) produced high-performing per-track specialists (100% survival on each native track) but overwrote earlier track competence (`circle` performance dropped from 36.0 gates to 4.2 after `figure8`, 3.0 after `split_s`, and 1.8 after `oval`, and collapsed to 0.8 ± 1.4 gates after the final `random` stage).
>
> **Takeaways for future work:**
> 1. Sample tracks **in parallel across vectorized environments** rather than sequential fine-tuning stages so every PPO update sees diverse gate geometries.
> 2. Add a **camera FOV / yaw-alignment penalty** (implemented for DCL in `rl_drones/rl/rewards_v2.py`) to the simulator reward before sim-to-real transfer, preventing ground-truth policies from flying sideways or backward through gates.

### 2. Phase 1 Perception V2 (`checkpoints/best_model_v2.pt`)

Trained on **122,950 frames** (110,655 train / 12,295 val across TII-Racing, EuRoC MAV, and UZH-FPV; 8 epochs, 57.3 min on RTX 5070). Fixing a pre-existing `EProPnP` Y-axis sign mismatch (`Y-up` 3D template vs `Y-down` image coordinates) and retraining yielded large gains in both validation loss and real-footage corner accuracy:

| Metric | Pre-Fix (Jan 2026) | Retrained (Dec 2026) | Improvement |
|---|---:|---:|---|
| Best Val Loss (total) | 0.3484 | **0.1913** | −45.1% |
| Best Val Pose Loss (EPro-PnP) | 0.0322 | **0.0049** | **6.56× lower** |
| Held-out `flight-05p-ellipse` RMSE (7,473 frames) | 49.0 px (0.128 norm) | **21.7 px** (0.056 norm) | **2.26× lower** |
| Held-out `flight-05p-ellipse` Mean Confidence | 0.9939 | **0.9985** | Per-corner RMSE 20.6–22.8 px |

### 3. Phase 2 Behavioral Cloning (`notebooks/04_behavioral_cloning.ipynb`)

- **Dataset:** 50,638 piloted samples from TII Racing (45,284 train / 5,354 val).
- **Model:** 519,220-parameter mHC policy (`150D → 4×64D×3 → 4D`), trained in 2.1 min on RTX 4070 (early-stopped at epoch 14, best at epoch 3).
- **Validation MSE:** **0.1773** best overall (eval per-channel MSE: yaw `0.073`, pitch `0.076`, roll `0.200`, thrust `0.362`).

### 4. Inference Latency Benchmarks

| Model | Input | Hardware | Mean | P99 | Notes |
|---|---|---|---:|---:|---|
| **PerceptionModelV2** (end-to-end, FP32) | 384×384 | RTX 5070 | **6.10 ms** | **6.17 ms** | BF16: 6.12 ms / 6.21 ms |
| **mHC Policy (`torch.compile`)** | 150D | RTX 5070 | **0.137 ms** | **0.146 ms** | **16.8×** speedup |
| **mHC Policy (uncompiled)** | 150D | RTX 5070 | 2.30 ms | 2.32 ms | Compile required for ≥500 Hz |
| ConvNeXt-Nano backbone *(historical)* | 384×384 | RTX 4070 | 4.96 ms | 5.01 ms | `notebooks/02_latency_benchmark.ipynb` |
| ResNet-18 V1 backbone *(historical)* | 224×224 | RTX 4070 | 1.68 ms | 2.01 ms | `notebooks/02_latency_benchmark.ipynb` |
| MobileNetV3-Large V1 *(historical)* | 224×224 | RTX 4070 | 3.97 ms | 4.07 ms | `notebooks/02_latency_benchmark.ipynb` |

---

## Project Structure

```text
rl-drones/
├── pyproject.toml
├── configs/
│   └── default.yaml                 # V1/V2 model, training, and RL configuration
├── assets/
│   ├── sim/                         # Recorded simulator rollout GIFs
│   └── perception/                  # Real TII Racing perception demo GIF
├── rl_drones/
│   ├── models/
│   │   ├── backbone.py              # V1 ResNet-18 / MobileNetV3 backbone
│   │   ├── convnext_backbone.py     # V2 ConvNeXt-Nano backbone
│   │   ├── corner_head.py           # V2 4-corner soft-argmax heatmap head
│   │   ├── latent_head.py           # V2 128D VICReg latent head
│   │   ├── epro_pnp.py              # V2 differentiable EPro-PnP 6-DoF pose
│   │   └── perception_v2.py         # Unified PerceptionModelV2
│   ├── data/
│   │   ├── base.py                  # DroneSample schema & dataset base
│   │   ├── tii_racing.py            # TII Racing loader (4-corner gate labels)
│   │   ├── tii_bc_dataset.py        # TII piloted behavioral cloning dataset
│   │   ├── euroc.py                 # EuRoC MAV dataset loader
│   │   ├── uzh_fpv.py               # UZH-FPV dataset loader
│   │   ├── calibration.py           # Camera intrinsics & undistortion helpers
│   │   ├── sync.py                  # Frame/telemetry timestamp synchronization
│   │   └── transforms.py            # Image & corner-preserving augmentations
│   ├── training/
│   │   └── phase1_perception.py     # Phase 1 perception training utilities
│   ├── sim/
│   │   ├── dynamics.py              # GPU-batched MonoRace-style quadrotor physics
│   │   ├── gates.py                 # 7 track layouts & gate pass/collision logic
│   │   ├── env.py                   # Batched Gymnasium-compatible DroneRacingSimEnv
│   │   ├── renderer.py              # 3D matplotlib visualization & camera rendering
│   │   └── README.md                # Detailed simulator docs & reward design
│   └── rl/
│       ├── mhc_policy.py            # mHCPolicyNetwork (Sinkhorn-Knopp mixing)
│       ├── bc_policy.py             # Behavioral cloning wrapper for mHC
│       ├── custom_policy.py         # SB3 mHCActorCriticPolicy & checkpoint loader
│       ├── env.py                   # Live DCL Gymnasium environment
│       ├── obs_builders.py          # V1 2080D stacked observation builder
│       ├── obs_builders_v2.py       # V2 150D hybrid state observation builder
│       ├── rewards.py               # V1 racing reward
│       ├── rewards_v2.py            # V2 Swift-inspired reward with FOV hinge
│       ├── actions.py               # Gamepad / continuous action handlers
│       ├── state_setters.py         # Episode reset handlers
│       ├── terminal_conditions.py   # Crash & timeout termination logic
│       └── SETUP.md                 # Linux / DCL live environment setup
├── scripts/
│   ├── train_rl_sim.py              # Single-track GPU-batched PPO training
│   ├── train_multi_track.py         # Multi-track sequential curriculum trainer
│   ├── eval_rl_sim.py               # Deterministic simulator policy evaluation
│   ├── record_demos.py              # Headless 1.0x real-time simulator GIF recorder
│   ├── train_rl.py                  # Live DCL PPO training with BC warm-start
│   ├── eval_rl.py                   # Live DCL RL evaluation
│   ├── eval_bc.py                   # Live DCL BC evaluation
│   ├── eval_bc_sim.py               # Simulator BC evaluation
│   ├── train_perception.py          # Perception CLI training entrypoint
│   ├── live_perception.py           # Real-time perception overlay viewer
│   ├── download_datasets.py         # TII / EuRoC / UZH-FPV downloader
│   ├── benchmark_inference.py       # Backbone inference benchmark
│   ├── benchmark_mhc_policy.py      # mHC vs MLP compiled latency audit
│   └── export_onnx.py               # ONNX export, parity check & benchmark
├── tests/
│   ├── test_sim.py                  # Physics, gates, 150D obs & env unit tests
│   └── test_dataloader.py           # Dataset schema, transform & sync unit tests
└── notebooks/
    ├── 01_visual_validation.ipynb   # Dataset & corner label inspection
    ├── 02_latency_benchmark.ipynb   # RTX 4070 backbone latency benchmarks
    ├── 03_train_phase1.ipynb        # Phase 1 V2 perception training & validation
    └── 04_behavioral_cloning.ipynb  # Phase 2 BC training on TII human flights
```

---

## Quick Start

### Install & Run Tests

```bash
pip install -e ".[dev]"
pytest
```

### Evaluate Simulator RL & Record Demo GIFs

```bash
# Deterministic evaluation on circle track (10 episodes x 20s)
python scripts/eval_rl_sim.py \
  --checkpoint checkpoints/ppo_sim_circle.zip \
  --track circle --episodes 10 --max-steps 1000 --seed 42

# Record a headless 1.0x real-time (25 fps) simulator demo GIF
python scripts/record_demos.py \
  --checkpoint checkpoints/ppo_sim_circle.zip \
  --track circle --output assets/sim/circle.gif
```

### Train Policies & Perception

```bash
# Single-track GPU-batched PPO (~50k steps/sec at 8,192 envs; ~33 min for 100M steps)
python scripts/train_rl_sim.py --track circle --timesteps 100000000

# Sequential multi-track curriculum (circle -> figure8 -> split_s -> oval -> random)
python scripts/train_multi_track.py --steps-per-track 100000000

# Benchmark compiled vs uncompiled mHC policy latency
python scripts/benchmark_mhc_policy.py

# Download public datasets for Phase 1 perception / Phase 2 BC (optional; not needed for sim RL)
python scripts/download_datasets.py --tii-racing   # TII-Racing (52 GB, 4-corner gate labels)
python scripts/download_datasets.py                # EuRoC MAV (5 GB) + UZH-FPV (12 GB)
```

- **Phase 1 Perception V2:** Run [`notebooks/03_train_phase1.ipynb`](notebooks/03_train_phase1.ipynb) → outputs `checkpoints/best_model_v2.pt`.
- **Phase 2 Behavioral Cloning:** Run [`notebooks/04_behavioral_cloning.ipynb`](notebooks/04_behavioral_cloning.ipynb) → outputs `checkpoints/bc_policy.pt`.
- **Simulator & DCL Docs:** See [`rl_drones/sim/README.md`](rl_drones/sim/README.md) for simulator internals and [`rl_drones/rl/SETUP.md`](rl_drones/rl/SETUP.md) for Linux/DCL Acro-mode setup.

---

## Pretrained Checkpoints

Large binary checkpoints are **not committed to git**; the 5 archived release weights (`274 MiB` total) plus `SHA256SUMS.txt` are hosted on the [**`v0.1.0-checkpoints` GitHub Release**](https://github.com/colinlevine/rl-drones/releases/tag/v0.1.0-checkpoints):

| File | Size | Description | Verified Performance |
|---|---:|---|---|
| `best_model_v2.pt` | 201 MiB | Phase 1 V2 Perception (ConvNeXt-Nano + EPro-PnP, Y-down) | 21.7 px RMSE, 0.9985 conf (`flight-05p-ellipse`) |
| `ppo_sim_circle.zip` | 18.2 MiB | mHC-PPO specialist (`circle`) | 36.0 ± 0.0 gates/20s, 15.4 m/s, 100% survival |
| `ppo_sim_split_s.zip` | 18.2 MiB | mHC-PPO specialist (`split_s`) | 36.9 ± 0.3 gates/20s, 13.0 m/s, 100% survival |
| `ppo_sim_oval.zip` | 18.2 MiB | mHC-PPO specialist (`oval`) | 22.1 ± 0.3 gates/20s, 18.9 m/s, 100% survival |
| `ppo_sim_figure8.zip` | 18.2 MiB | mHC-PPO specialist (`figure8`) | 22.1 ± 0.5 gates/20s, 13.0 m/s, 100% survival |

All PPO `.zip` checkpoints use `rl_drones.rl.custom_policy.mHCActorCriticPolicy` and load directly via `stable_baselines3.PPO.load(path)` without custom overrides.

---

## Deployment Notes

```bash
# Export perception backbone to ONNX with parity validation & latency benchmark
python scripts/export_onnx.py \
  --checkpoint checkpoints/best_model_v2.pt \
  --validate --benchmark
```

- **mHC Policy Export:** Instantiate `mHCPolicyNetwork(input_dim=150, use_unrolled_sinkhorn=True)` to unroll the 3 Sinkhorn-Knopp iterations statically for ONNX / TensorRT on edge GPUs (e.g., Jetson Orin NX).
- **Real Camera Input:** Undistort barrel lens distortion via `cv2.initUndistortRectifyMap` + `cv2.remap` before resizing to `384×384` for inference.

---

## References

- **mHC (Manifold-constrained Hyper-Connections):** [DeepSeek-AI, arXiv:2512.24880](https://arxiv.org/abs/2512.24880)
- **MonoRace (2025 A2RL Winner):** [arXiv:2601.15222](https://arxiv.org/html/2601.15222)
- **EPro-PnP-v2:** [tjiiv-cprg/EPro-PnP-v2](https://github.com/tjiiv-cprg/EPro-PnP-v2)
- **TII Racing Dataset:** [tii-racing/drone-racing-dataset](https://github.com/tii-racing/drone-racing-dataset)
- **timm ConvNeXt:** [huggingface.co/docs/timm/models/convnext](https://huggingface.co/docs/timm/models/convnext)

## License

Released under the MIT License.
