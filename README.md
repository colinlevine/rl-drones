# AI Grand Prix - Autonomous Drone Racing Framework

## Overview

Modern hybrid architecture for autonomous drone racing in DCL (Drone Champions League), designed to compete against MonoRace (2025 A2RL winner).

**Key Features:**
- ConvNeXt-Nano backbone with 7×7 kernels for better spatial reasoning
- Full corner detection (4 keypoints) instead of centroid only
- EPro-PnP for differentiable 6-DoF pose estimation
- 150D hybrid state vector (vs 2080D in V1)
- mHC Policy with manifold-constrained hyper-connections

Target: <2ms perception + <0.15ms policy on RTX 4070 for 500Hz control.

---

## Architecture

### V2 Modern Hybrid Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        MODERN HYBRID ARCHITECTURE                            │
│                                                                              │
│  DCL Screen ──▶ 384×384                                                      │
│                    │                                                         │
│                    ▼                                                         │
│           ┌────────────────┐                                                 │
│           │  ConvNeXt-Nano │  5M params, 7×7 kernels                         │
│           │    Backbone    │  Better global shape perception                 │
│           └───────┬────────┘                                                 │
│                   │                                                          │
│                   ▼                                                          │
│            Feature Maps [B, 640, 12, 12]                                     │
│                   │                                                          │
│      ┌────────────┴────────────┐                                             │
│      ▼                         ▼                                             │
│ ┌──────────────┐        ┌──────────────┐                                     │
│ │ Corner Head  │        │ Latent Head  │                                     │
│ │ (8 xy + 4 σ) │        │ (GAP → 128D) │                                     │
│ └──────┬───────┘        └──────┬───────┘                                     │
│        │                       │                                             │
│        ▼                       │                                             │
│ ┌──────────────┐               │                                             │
│ │   EPro-PnP   │ ◄── Differentiable geometry                                │
│ │  (6-DoF + σ) │                                                             │
│ └──────┬───────┘               │                                             │
│        │                       │                                             │
│        ▼                       ▼                                             │
│ ┌────────────────────────────────────────┐                                   │
│ │        Hybrid State Vector (150D)      │                                   │
│ │  gate_pose(6) + covariance(6) +        │                                   │
│ │  corner_conf(4) + velocity(6) +        │                                   │
│ │  latent_context(128)                   │                                   │
│ └────────────────┬───────────────────────┘                                   │
│                  │                                                           │
│                  ▼                                                           │
│         ┌────────────────┐                                                   │
│         │   mHC Policy   │ ◄── Manifold-constrained hyper-connections       │
│         │  (4 streams,   │     (DeepSeek arXiv:2512.24880)                   │
│         │   3 layers)    │                                                   │
│         └───────┬────────┘                                                   │
│                 │                                                            │
│                 ▼                                                            │
│    [throttle, yaw, pitch, roll] → Virtual Gamepad → DCL                      │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Why This Architecture?

| Component | V1 (Legacy) | V2 (Modern) | Rationale |
|-----------|-------------|-------------|-----------|
| **Backbone** | ResNet-18 (512D) | ConvNeXt-Nano (640D) | 7×7 kernels capture larger context |
| **Gate Detection** | Centroid (2D) | 4 corners (8D) | Full geometry for pose estimation |
| **Pose** | Implicit in features | Explicit via EPro-PnP | Differentiable, interpretable |
| **Observation** | 2080D (4×520D stacked) | 150D hybrid state | Compact, no frame stacking |
| **Policy** | MLP (256×256) | mHC (4 streams, 3 layers) | Structured, stable training |

### Why ConvNeXt over ResNet?

- **7×7 kernels** vs 3×3: Larger receptive field captures gate structure
- **LayerNorm** vs BatchNorm: More stable for small batches
- **Modern architecture**: Better accuracy/compute tradeoff (5M params)
- **Spatial features**: Better for corner localization task

### Why mHC Policy?

The mHC (Manifold-constrained Hyper-Connection) policy from DeepSeek (arXiv:2512.24880) replaces standard MLPs with a structured multi-stream architecture that provides better gradient flow and interpretability.

**Architecture:**
```
150D state → Input Projection (150→256) → [mHC Layer ×3] → Action Head → 4D action
                                              ↓
                                    ┌─────────────────────┐
                                    │   mHC Layer (×3)    │
                                    │                     │
                                    │  ┌───┬───┬───┬───┐  │
                                    │  │ S1│ S2│ S3│ S4│  │  4 parallel streams
                                    │  └─┬─┴─┬─┴─┬─┴─┬─┘  │  (64D each)
                                    │    │   │   │   │    │
                                    │    └───┴─┬─┴───┘    │
                                    │          ↓          │
                                    │   Sinkhorn-Knopp    │  Doubly stochastic mixing
                                    │      (P matrix)     │
                                    │          ↓          │
                                    │    Stream Mixing    │
                                    └─────────────────────┘
```

**Sinkhorn-Knopp Algorithm:**

The key innovation is using Sinkhorn-Knopp to project learned weights onto the Birkhoff Polytope (the set of doubly stochastic matrices). This ensures stream combination weights satisfy:
- Each row sums to 1 (each output gets full contribution)
- Each column sums to 1 (each stream contributes equally overall)

```python
# Sinkhorn-Knopp: Alternating row/column normalization in log-space
for _ in range(3):  # FIXED iterations - critical for real-time!
    log_alpha = log_alpha - logsumexp(log_alpha, dim=-1)  # Row normalize
    log_alpha = log_alpha - logsumexp(log_alpha, dim=-2)  # Col normalize
P = exp(log_alpha)  # Doubly stochastic matrix
```

**Why this matters for drone control:**
- **Stable gradients**: Manifold constraints prevent mode collapse during RL training
- **Interpretable**: Can visualize which streams handle which flight regimes
- **Structured inductive bias**: 4 streams can specialize (e.g., hover, forward, turns, recovery)
- **No frame stacking**: 150D hybrid state vs 2080D stacked features

**Novel Application to RL:**

This is a **novel application** of mHC to reinforcement learning. The [DeepSeek paper](https://arxiv.org/abs/2512.24880) (December 2025) introduced mHC to stabilize training of large language models - they found that unconstrained hyper-connections caused gradient explosions (up to 3000× signal gain) in 27B parameter models.

We adapt mHC to drone racing policy networks because RL training faces similar instability challenges:
- **Noisy gradients** from sparse rewards and high variance returns
- **Distribution shift** as the policy improves and sees new states
- **Credit assignment** over long trajectories (multiple gates)

The doubly stochastic constraint provides a form of implicit regularization that keeps gradients well-behaved throughout training. Early experiments suggest faster convergence compared to standard MLPs, though rigorous ablation studies are ongoing

**Efficiency (Critical for 100-500Hz control):**

| Requirement | Implementation | Why |
|-------------|----------------|-----|
| Fixed Sinkhorn iters | 3 iterations | Variable iterations = variable latency = crashes |
| Pure GPU ops | No .cpu() calls | H2D transfers kill latency on Orin NX |
| 64D per stream | 256/4 = 64 | Saturates GPU SMs without excessive compute |
| `torch.compile` | **REQUIRED** | 10x speedup (0.14ms vs 2.3ms) |

---

## Project Structure

```
ai-drone/
├── pyproject.toml
├── configs/
│   └── default.yaml           # V1 and V2 configurations
├── drone_racing/
│   ├── models/
│   │   ├── backbone.py        # V1: ResNet-18 + heads
│   │   ├── convnext_backbone.py  # V2: ConvNeXt-Nano
│   │   ├── corner_head.py     # V2: Corner detection
│   │   ├── latent_head.py     # V2: Latent context
│   │   ├── epro_pnp.py        # V2: Differentiable PnP
│   │   └── perception_v2.py   # V2: Unified model
│   ├── data/
│   │   ├── base.py            # DroneSample with corner fields
│   │   ├── tii_racing.py      # TII Racing with corner labels
│   │   └── ...
│   ├── training/
│   │   ├── phase1_perception.py     # V1 training
│   │   └── phase1_perception_v2.py  # V2 training
│   ├── sim/                   # NEW: MonoRace-style physics simulator
│   │   ├── dynamics.py        # Quadrotor physics (MonoRace equations)
│   │   ├── gates.py           # Gate system (pass/collision detection)
│   │   ├── env.py             # Gymnasium environment (25k+ steps/sec)
│   │   ├── renderer.py        # Optional 3D visualization
│   │   └── README.md          # Detailed documentation
│   └── rl/
│       ├── env.py             # Gymnasium env for DCL (V1/V2 modes)
│       ├── obs_builders.py    # V1: 2080D stacked
│       ├── obs_builders_v2.py # V2: 150D hybrid + corner caching
│       ├── rewards.py         # V1: Basic reward function
│       ├── rewards_v2.py      # V2: SOTA reward (hinge, progress, smoothness)
│       ├── mhc_policy.py      # mHC policy network
│       ├── bc_policy.py       # BC policy wrapper (mHC for supervised learning)
│       ├── custom_policy.py   # SB3 mHCActorCriticPolicy wrapper
│       └── SETUP.md           # DCL/Linux setup instructions
├── scripts/
│   ├── train_rl.py            # RL training in DCL with BC warm-start
│   ├── train_rl_sim.py        # RL training in physics simulator
│   ├── eval_rl.py             # Deterministic evaluation
│   ├── eval_bc.py             # BC policy evaluation in DCL
│   └── export_onnx.py         # ONNX export with validation
└── notebooks/
    ├── 01_visual_validation.ipynb
    ├── 02_latency_benchmark.ipynb
    ├── 03_train_phase1.ipynb    # Phase 1: V2 perception training
    └── 04_behavioral_cloning.ipynb  # Phase 2: BC training on human demos
```

---

## Training Pipeline

### Phase 1: V2 Perception Pretraining

Train via notebook: `notebooks/03_train_phase1.ipynb`

**Datasets:**
- TII-Racing (~92k samples) - WITH 4-corner gate labels (primary)
- EuRoC (~6.6k samples) - no gate labels (visual diversity)
- UZH-FPV (~24k samples) - no gate labels (high-speed FPV)

Samples without gate labels have zero visibility, so they contribute to latent regularization but not corner/pose/conf losses.

**Loss Weights:**

| Loss | Weight | Formula | Purpose |
|------|--------|---------|---------|
| Corner | 1.0 | MSE on [0,1] coords, visibility-weighted | Primary: gate corner detection |
| Pose | 0.5 | Smooth L1 on normalized reprojection error | EPro-PnP 6-DoF pose |
| Confidence | 0.2 | BCE(pred_conf, visibility) | Corner visibility calibration |
| Latent (VICReg) | 1.0 | variance_hinge + covariance_penalty | Decorrelated feature learning |

**Total loss:** `L = 1.0×corner + 0.5×pose + 0.2×conf + 1.0×latent`

**VICReg Latent Regularization:**
- **Variance term**: Hinge loss encouraging std ≥ 1 per dimension
- **Covariance term**: Penalizes correlations between latent dimensions
- Learns independent, informative features vs simple variance maximization

**LR Schedule:**
- Optimizer: AdamW (lr=1e-4, weight_decay=1e-5)
- Scheduler: ReduceLROnPlateau (factor=0.5, patience=3, min_lr=1e-6)
- Early stopping: patience=10 epochs

**Output:** `checkpoints/best_model_v2.pt`

### Phase 2: Behavioral Cloning (BC)

Train an mHC policy to imitate human pilots from TII Racing piloted flights. This provides a strong initialization for RL training.

**Train via notebook:** `notebooks/04_behavioral_cloning.ipynb`

**Dataset:** ~50k piloted samples from 5 TII flights

**Pipeline:**
1. Load frozen PerceptionModelV2 from Phase 1
2. Load TII dataset (piloted flights only)
3. Extract (150D observation, 4D action) pairs
4. Train mHC policy via supervised learning (MSE loss)
5. Save for RL warm-start

**Architecture:**
```
150D hybrid state → mHC (4 streams × 3 layers × 256D) → 4D action
```

The BC policy uses the same `mHCPolicyNetwork` as RL, enabling direct weight transfer:
- BC state dict keys: `mhc.*`
- SB3 state dict keys: `policy_net.*`
- Mapping: `mhc.X` → `policy_net.X`

**Training Config:**
- Optimizer: AdamW (lr=3e-4, weight_decay=1e-5)
- Scheduler: ReduceLROnPlateau (factor=0.5, patience=5)
- Early stopping: patience=10 epochs
- Loss: MSE between predicted and human pilot actions

**Control Channel Normalization (PWM → RL):**

| Channel | TII Convention | RL Convention | Formula |
|---------|---------------|---------------|----------|
| Thrust | 2000=up, 1000=down | +1=up, -1=down | `(ch - 1500) / 500` |
| Yaw | >1500=right | +1=right | `(ch - 1500) / 500` |
| Pitch | >1500=back | +1=backward | `(ch - 1500) / 500` |
| Roll | >1500=right | +1=right | `(ch - 1500) / 500` |

All channels use the same formula - TII and RL conventions now match directly.

**Output:** `checkpoints/bc_policy.pt`

### Phase 3: RL Training with BC Warm-Start

Fine-tune the BC policy using PPO in the DCL environment.

**Run:** `python scripts/train_rl.py`

```python
from stable_baselines3 import PPO
from drone_racing.rl import make_env_v2, mHCActorCriticPolicy

# Create V2 environment
env = make_env_v2(checkpoint_path="checkpoints/best_model_v2.pt")

# Train with mHC policy (BC weights loaded automatically)
model = PPO(
    mHCActorCriticPolicy,
    env,
    policy_kwargs=dict(
        hidden_dim=256,
        num_streams=4,
        num_layers=3,
    ),
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
)

model.learn(total_timesteps=1_000_000)
```

**BC Warm-Start:** The training script automatically loads `checkpoints/bc_policy.pt` if it exists, mapping `mhc.*` weights to `policy_net.*`. This provides a much better starting point than random initialization.

**Output:** `checkpoints/ppo_drone_racing.zip`

### Phase 3b: RL Training in Simulator (GPU-Accelerated)

For fast iteration without DCL, train in the GPU-vectorized physics simulator:

**Run:** `python scripts/train_rl_sim.py`

```python
from drone_racing.sim import DroneRacingSimEnv

# GPU-batched physics simulation (default)
env = DroneRacingSimEnv(
    num_envs=256,           # Batched on GPU
    device="cuda",
    track="oval",
    domain_rand=False,      # Not yet implemented for GPU
)

# Same 150D observation space as real perception
obs, info = env.reset()     # obs.shape = (256, 150)
```

**Key Features:**
- **~50k steps/sec** PPO training with 8192 envs (1B steps in ~5.5 hours)
- GPU-batched physics (env stepping: ~700k+ steps/sec)
- **Same observation format**: 150D hybrid state, seamless policy transfer
- **Monitor env**: `--monitor-env` to render env 0 while others train

**Training commands:**
```bash
# Default: 1B steps, 8192 envs (~5.5 hours on RTX 4070)
python scripts/train_rl_sim.py

# Shorter run
python scripts/train_rl_sim.py --timesteps 100000000  # 100M steps, ~33 min

# With visual monitoring of env 0
python scripts/train_rl_sim.py --monitor-env

# Resume from checkpoint
python scripts/train_rl_sim.py --resume checkpoints/sim_rl/ppo_sim.interrupted.zip

# CPU fallback (for debugging)
python scripts/train_rl_sim.py --cpu --n-envs 8
```

**When to use simulator vs DCL:**

| Scenario | Use Simulator | Use DCL |
|----------|---------------|---------|
| Initial policy training | Yes | |
| Hyperparameter search | Yes | |
| Architecture experiments | Yes | |
| Testing perception | | Yes |
| Final validation | | Yes |
| Real competition prep | | Yes |

See `drone_racing/sim/README.md` for detailed documentation.

**Output:** `checkpoints/sim_rl/ppo_sim.zip`

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -e .
```

### 2. Download TII Racing Dataset

```bash
python scripts/download_datasets.py --tii-racing
```

### 3. Train V2 Perception (Phase 1)

Run `notebooks/03_train_phase1.ipynb` in Jupyter.

### 4. Train Behavioral Cloning (Phase 2)

Run `notebooks/04_behavioral_cloning.ipynb` in Jupyter.

This trains an mHC policy to imitate human pilots, providing a warm-start for RL.

### 5. (Optional) Evaluate BC Policy

```bash
python scripts/eval_bc.py --checkpoint checkpoints/bc_policy.pt
```

Test the BC policy in DCL before RL training to verify it produces reasonable behavior.

### 6. Train RL Policy (Phase 3)

```bash
python scripts/train_rl.py --checkpoint checkpoints/best_model_v2.pt
```

BC weights are automatically loaded from `checkpoints/bc_policy.pt` if available.

Training time is automatically tracked across pause/resume sessions in `checkpoints/rl_checkpoints/training_metadata.json`.

### 7. Evaluate RL & Export

```bash
# Evaluate trained RL agent (deterministic, torch.compile + BF16)
python scripts/eval_rl.py --checkpoint checkpoints/rl_checkpoints/ppo_drone_500000_steps.zip --episodes 20

# Export perception backbone to ONNX for deployment
python scripts/export_onnx.py --checkpoint checkpoints/best_model_v2.pt --validate --benchmark
```

---

## Datasets

| Dataset | Samples | Corner Labels | Use Case |
|---------|---------|---------------|----------|
| TII-Racing | ~92k | Yes (YOLO format) | Primary V2 training |
| EuRoC MAV | ~6.6k | No | Visual diversity |
| UZH-FPV | ~15k+ | No | High-speed FPV (optional) |

**TII Racing YOLO format with corners:**
```
0 cx cy w h tlx tly tlv trx try trv brx bry brv blx bly blv
```
- `cx, cy, w, h`: Bounding box center and size
- `tl/tr/br/bl`: Top-left, top-right, bottom-right, bottom-left corners
- `tlx, tly`: Corner coordinates (normalized)
- `tlv`: Corner visibility (0 or 1)

---

## Configuration

Key config sections in `configs/default.yaml`:

```yaml
# V2 Model
model_v2:
  backbone: "convnext_nano"
  image_size: 384
  latent_dim: 128

# V2 Training
phase1_v2:
  batch_size: 16
  corner_loss_weight: 1.0
  pose_loss_weight: 0.5

# RL with mHC
rl:
  policy: "mhc"
  mhc_hidden_dim: 256
  mhc_num_streams: 4
  mhc_num_layers: 3
  use_v2: true
```

---

## Performance

### Inference Latency (RTX 4070)

| Model | Input Size | Mean | P99 | Status |
|-------|------------|------|-----|--------|
| V1 ResNet-18 | 224×224 | 1.6ms | 1.7ms | PASS |
| V2 ConvNeXt-Nano | 384×384 | ~2ms | ~2.5ms | PASS |
| mHC Policy (compiled) | 150D | 0.13ms | 0.14ms | PASS |
| mHC Policy (uncompiled) | 150D | 2.1ms | 2.3ms | FAIL |

### mHC Efficiency Audit

**CRITICAL:** `torch.compile` is **required** for production deployment.

```bash
# Run efficiency benchmark
python scripts/benchmark_mhc_policy.py

# Results (RTX 4070):
# ┌────────────────────────┬─────────┬──────────┬────────┐
# │ Metric                 │ Result  │ Target   │ Status │
# ├────────────────────────┼─────────┼──────────┼────────┤
# │ Sinkhorn Iterations    │ 3 fixed │ 3-5      │ PASS   │
# │ GPU Purity             │ 100%    │ No .cpu()│ PASS   │
# │ P99 Latency            │ 0.14ms  │ <1.5ms   │ PASS   │
# │ Overhead vs MLP        │ 0.70x   │ <2.0x    │ PASS   │
# └────────────────────────┴─────────┴──────────┴────────┘
```

**Usage:**
```python
# TRAINING: No compile (SB3 manages model, gradients work better uncompiled)
from drone_racing.rl import mHCPolicyNetwork
policy = mHCPolicyNetwork(input_dim=150)

# INFERENCE: Auto-compiles for 500Hz control
from drone_racing.rl import create_mhc_policy
policy = create_mhc_policy(device="cuda")  # 0.14ms P99

# ONNX EXPORT: For TensorRT deployment on Orin NX
policy = mHCPolicyNetwork(input_dim=150, use_unrolled_sinkhorn=True)
torch.onnx.export(policy, torch.randn(1, 150), "policy.onnx", opset_version=18)
```

**Note:** ONNX export requires `use_unrolled_sinkhorn=True` to avoid dynamic control flow. The unrolled version explicitly unrolls the 3 Sinkhorn iterations for TensorRT compatibility.

### RL Environment

The `DroneRacingEnv` is a Gymnasium environment that interfaces with DCL (Drone Champions League) running via Steam/Proton. It captures screen frames, runs perception inference, and sends control commands via a virtual gamepad.

**V2 Mode (150D hybrid state):**
```python
from drone_racing.rl import make_env_v2

env = make_env_v2(checkpoint_path="checkpoints/best_model_v2.pt")
obs, info = env.reset()  # obs.shape = (150,)
obs, reward, term, trunc, info = env.step(action)  # action.shape = (4,)
```

**DCL Game Setup (IMPORTANT):**

DCL must be set to **Acro Mode** for correct physics. Other modes add altitude/stabilization assist that will confuse the agent.

| DCL Mode | Throttle | Use for RL? |
|----------|----------|-------------|
| Arcade | Altitude-assisted | No |
| GPS | Stabilized + altitude hold | No |
| Angle | Stabilized | No |
| **Acro** | **Absolute thrust, full manual** | **Yes** |

**Action Space (4D continuous, [-1, 1]):**

| Index | Axis | Mapping | Notes |
|-------|------|---------|-------|
| 0 | Throttle | ABS_Y | +1=full thrust (climb), -1=zero thrust (fall), 0≈hover |
| 1 | Yaw | ABS_X | -1=left, +1=right |
| 2 | Pitch | ABS_RY | -1=forward, +1=backward |
| 3 | Roll | ABS_RX | -1=left, +1=right |

Note: The intuitive convention (+1=up) is used internally. The gamepad handler inverts throttle for Xbox Y-axis compatibility when interfacing with DCL.

**Control Channel Normalization (TII Racing ↔ RL):**

When using TII Racing dataset for behavioral cloning, control channels must be normalized:

| Channel | TII Convention | RL Convention | PWM → RL Formula |
|---------|---------------|---------------|------------------|
| Thrust | 2000=up, 1000=down | +1=up, -1=down | `(ch - 1500) / 500` |
| Yaw | >1500=right | +1=right | `(ch - 1500) / 500` |
| Pitch | >1500=back | +1=backward | `(ch - 1500) / 500` |
| Roll | >1500=right | +1=right | `(ch - 1500) / 500` |

All channels use the same formula - TII and RL conventions match directly (intuitive: +1=up).

```python
# PWM (1000-2000) → RL ([-1, 1])
thrust_rl = (channels_thrust - 1500) / 500  # 2000→+1 (up), 1000→-1 (down)
yaw_rl    = (channels_yaw - 1500) / 500
pitch_rl  = (channels_pitch - 1500) / 500
roll_rl   = (channels_roll - 1500) / 500

# RL ([-1, 1]) → PWM (1000-2000)
channels_thrust = 1500 + (thrust_rl * 500)  # +1→2000 (up), -1→1000 (down)
channels_yaw    = 1500 + (yaw_rl * 500)
channels_pitch  = 1500 + (pitch_rl * 500)
channels_roll   = 1500 + (roll_rl * 500)
```

**SOTA Reward Function (V2):**

The simulator combines 5 reward components tuned for fast gate navigation learning:

| Component | Default | Formula | Purpose |
|-----------|---------|---------|---------|
| **Gate Pass** | +50 | Sparse on gate traversal | Primary goal |
| **Progress** | scale=10 | `10 * (φ(t) - φ(t-1))` where φ=-tz | Strong navigation signal |
| **Velocity** | scale=0.5 | `0.5 * dot(v, gate_dir)` | Reward moving toward gate |
| **Crash** | -50 | Sparse on collision | Penalize crashes |
| **Smoothness** | λ=0.05 | `-0.05 * ||aₜ - aₜ₋₁||²` | Smooth control |

**Curriculum Learning:**

Four-stage curriculum with automatic progression when success_rate > 80%:

| Stage | v_max | Hinge | Goal |
|-------|-------|-------|------|
| 1 (Discovery) | 10 m/s | 0.75 | Learn to look at gates |
| 2 (Refinement) | 15 m/s | 0.85 | Moderate banking |
| 3 (High Speed) | 20 m/s | 0.90 | Near race pace |
| 4 (Superhuman) | None | 0.95 | Full send - no limits |

```python
# Manual curriculum control
env.set_curriculum_stage(2)

# Automatic progression (via CurriculumCallback in train_rl.py)
# Advances when success_rate > 0.8, saves checkpoint on stage change
```

### Hybrid State Breakdown (150D)

| Component | Dimensions | Description |
|-----------|------------|-------------|
| gate_pose | 6 | tx, ty, tz, rx, ry, rz |
| covariance | 6 | Uncertainty per pose component |
| corner_conf | 4 | Per-corner confidence |
| velocity | 6 | Estimated from pose history |
| latent_context | 128 | Abstract scene features |

---

## Deployment

### Resolution Handling

The RL environment automatically handles resolution conversion:
```
DCL window (any resolution) → mss capture → resize to 384×384 → model
```
No manual configuration needed. The `obs_builders_v2.py` captures the DCL window at native resolution and resizes using bilinear interpolation.

### ONNX Export

Export the trained perception backbone to ONNX:
```bash
python scripts/export_onnx.py \
    --checkpoint checkpoints/best_model.pt \
    --validate \
    --benchmark
```

This validates PyTorch vs ONNX output consistency and benchmarks inference speed.

### TensorRT Compilation

Convert ONNX to TensorRT for deployment on Jetson/Orin:
```bash
# On target device (Jetson Orin NX)
/usr/src/tensorrt/bin/trtexec \
    --onnx=backbone.onnx \
    --saveEngine=backbone.trt \
    --fp16 \
    --workspace=1024

# With INT8 quantization (requires calibration data)
/usr/src/tensorrt/bin/trtexec \
    --onnx=backbone.onnx \
    --saveEngine=backbone_int8.trt \
    --int8 \
    --calib=calibration_cache.txt
```

### Real Drone Deployment

**Important:** Undistort camera images before inference.

The RL policy was trained on clean DCL renders (no lens distortion). Real cameras have barrel distortion that must be corrected:

```python
import cv2

# Load calibration (from camera calibration procedure)
camera_matrix = np.load("calibration/camera_matrix.npy")
dist_coeffs = np.load("calibration/dist_coeffs.npy")

# Precompute undistort maps (do once at startup)
h, w = 1080, 1920
map1, map2 = cv2.initUndistortRectifyMap(
    camera_matrix, dist_coeffs, None, camera_matrix, (w, h), cv2.CV_32FC1
)

# In inference loop (~0.3ms on Orin)
frame_undistorted = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
```

**Deployment pipeline:**
```
Camera → Undistort → Resize 384×384 → TensorRT inference → Policy → Flight controller
```

---

## References

- [EPro-PnP-v2](https://github.com/tjiiv-cprg/EPro-PnP-v2) - Differentiable PnP
- [mHC Paper](https://arxiv.org/abs/2512.24880) - DeepSeek manifold constraints
- [MonoRace](https://arxiv.org/html/2601.15222) - 2025 A2RL winner architecture
- [timm ConvNeXt](https://huggingface.co/docs/timm/models/convnext) - Backbone implementation
- [TII Racing Dataset](https://github.com/tii-racing/drone-racing-dataset) - Training data

---

## Verification Checklist

### V2 Perception
- [ ] ConvNeXt-Nano backbone loads and runs
- [ ] Corner head produces [B, 4, 2] outputs
- [ ] EPro-PnP produces valid poses
- [ ] Latent head produces [B, 128] features
- [ ] Full model inference <2ms on RTX 4070

### V2 Training
- [ ] Corner regression loss decreases
- [ ] Pose reprojection error reasonable
- [ ] Confidence calibration converges
- [ ] 50 epoch training completes

### mHC Policy
- [x] Sinkhorn produces doubly stochastic matrices
- [x] Fixed 3 iterations (no convergence loops)
- [x] Pure GPU operations (no .cpu() calls)
- [x] P99 latency <1.5ms with torch.compile
- [x] Stream overhead <2x vs MLP (actually 0.70x!)
- [x] Policy outputs bounded to [-1, 1]
- [x] BC and RL use same mHCPolicyNetwork architecture
- [ ] Stream weights interpretable

### Behavioral Cloning
- [x] BCPolicy wraps mHCPolicyNetwork
- [x] Weight mapping: mhc.* → policy_net.*
- [x] All 41 BC weights map to SB3 policy
- [ ] BC training loss converges
- [ ] Per-channel MSE reasonable
- [ ] BC policy flies in DCL (eval_bc.py)

### RL Training
- [x] mHCActorCriticPolicy integrates with SB3
- [x] BC weights auto-loaded into PPO actor
- [ ] PPO training loop runs
- [ ] Curriculum advances through stages

### V2 Reward Function
- [x] Hinge penalty: 0 when corners < 0.8, exponential when ≥ 0.8
- [x] Progress reward: positive when approaching gate (tz decreasing)
- [x] Smoothness penalty: higher for larger action changes
- [x] Corner caching: obs_builder.last_corners populated after get_observation()
- [x] Curriculum stages update correctly

### End-to-End
- [x] V2 env produces 150D observations
- [x] V2 env passes corners to reward function
- [ ] mHC policy integrates with SB3
- [ ] Agent navigates first gate
- [ ] Comparison vs MonoRace baseline
