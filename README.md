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
│   └── rl/
│       ├── env.py             # Gymnasium env (V1/V2 modes)
│       ├── obs_builders.py    # V1: 2080D stacked
│       ├── obs_builders_v2.py # V2: 150D hybrid + corner caching
│       ├── rewards.py         # V1: Basic reward function
│       ├── rewards_v2.py      # V2: SOTA reward (hinge, progress, smoothness)
│       ├── mhc_policy.py      # mHC policy network
│       ├── custom_policy.py   # SB3 policy wrapper
│       └── ...
├── scripts/
│   ├── train_rl.py            # RL training with time tracking
│   ├── eval_rl.py             # Deterministic evaluation
│   └── export_onnx.py         # ONNX export with validation
└── notebooks/
    ├── 01_visual_validation.ipynb
    ├── 02_latency_benchmark.ipynb
    └── 03_train_phase1.ipynb    # V2 perception training (4-corner + EPro-PnP)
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

### Phase 2: RL Training with mHC Policy

```python
from stable_baselines3 import PPO
from drone_racing.rl import make_env_v2, mHCActorCriticPolicy

# Create V2 environment
env = make_env_v2(checkpoint_path="checkpoints/best_model_v2.pt")

# Train with mHC policy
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

### 3. Train V2 Perception

Run `notebooks/03_train_phase1.ipynb` in Jupyter.

### 4. Train RL Policy

```bash
python scripts/train_rl.py --checkpoint checkpoints/best_model_v2.pt
```

Training time is automatically tracked across pause/resume sessions in `checkpoints/rl_checkpoints/training_metadata.json`.

### 5. Evaluate & Export

```bash
# Evaluate trained agent (deterministic, torch.compile + BF16)
python scripts/eval_rl.py --checkpoint checkpoints/rl_checkpoints/ppo_drone_500000_steps.zip --episodes 20

# Export perception backbone to ONNX with validation
python scripts/export_onnx.py --checkpoint checkpoints/best_model.pt --validate --benchmark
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
| 0 | Throttle | ABS_Y | -1=full thrust (climb), +1=zero thrust (fall), 0≈hover |
| 1 | Yaw | ABS_X | -1=left, +1=right |
| 2 | Pitch | ABS_RY | -1=forward, +1=backward |
| 3 | Roll | ABS_RX | -1=left, +1=right |

Note: Throttle uses gamepad Y-axis convention (inverted). The agent learns this mapping through RL.

**SOTA Reward Function (V2):**

The `RacingRewardV2` combines 5 components designed to beat MonoRace:

| Component | Formula | Purpose |
|-----------|---------|---------|
| **Hinge Penalty** | `-λ·exp(k·(d_max - threshold))` | Keep corners away from PnP failure edges |
| **Progress** | `φ(s_t) - φ(s_{t-1})` where φ = -tz | Reward momentum toward gate |
| **Smoothness** | `-λ·Σ(aₜ - aₜ₋₁)²` | Prevent ESC-damaging oscillations |
| **Gate Pass** | `+20` (sparse) | Successful traversal |
| **Crash** | `-100` (sparse) | Collision penalty |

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
- [ ] PPO training loop runs
- [ ] Stream weights interpretable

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
