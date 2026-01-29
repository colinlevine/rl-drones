# AI Grand Prix - Autonomous Drone Racing Framework

## Overview

Two-stage training pipeline for autonomous drone racing in DCL (Drone Champions League):
1. **Phase 1:** Train a perception model to understand drone motion and gate positions
2. **RL:** Train a policy to fly using the frozen perception features

Target: <10ms inference on RTX 4070 for real-time control.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                     PHASE 1: PerceptionModel (Frozen)                   │
│                     Trained on EuRoC + TII-Racing data                  │
│                                                                         │
│  ┌─────────────────┐                                                    │
│  │   ResNet-18     │──┬──▶ PoseHead (512→256→256→6) ──▶ delta pose     │
│  │   Backbone      │  │    (tx, ty, tz, rx, ry, rz)                     │
│  │                 │  │                                                 │
│  │  Image → 512D   │  └──▶ GateHead (512→128→2) ──▶ gate centroid      │
│  └─────────────────┘       (cx, cy in [0,1])                            │
└─────────────────────────────────────────────────────────────────────────┘
                │                    │                    │
                ▼                    ▼                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              RL Observation: 520D per frame × 4 frames = 2080D          │
│                                                                         │
│    [512D backbone features | 6D pose | 2D gate] × 4 stacked frames      │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    RL Policy (Stable-Baselines3 PPO)                    │
│                                                                         │
│              MLP: 2080D → 256 → 256 → 4D continuous actions             │
│                   (throttle, yaw, pitch, roll)                          │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        DCL via Virtual Gamepad                          │
│                     (python-uinput Xbox 360 controller)                 │
└─────────────────────────────────────────────────────────────────────────┘
```

### Why This Architecture?

| Component | Choice | Rationale |
|-----------|--------|-----------|
| **Backbone** | ResNet-18 | Fast (1.6ms), proven, 512D features |
| **Phase 1 Task** | Delta-pose prediction | Teaches depth/motion without labels |
| **Gate Head** | Centroid regression | Gives RL "where is the gate?" signal |
| **RL Obs** | 4 stacked frames | Temporal info via concatenation |
| **RL Policy** | MLP (not Transformer) | Fixed-size input, faster, simpler |
| **Frame Stack** | 4 frames | Velocity/acceleration inference |

**Why MLP instead of Transformer for RL?**
- Observation is fixed 2080D vector, not variable-length sequence
- No need for attention—all features equally important
- MLPs are ~10x faster for fixed-size inputs
- Transformers excel at sequences (language, video tokens), not concatenated vectors

---

## Project Structure

```
ai-drone/
├── pyproject.toml
├── configs/
│   └── default.yaml           # Hyperparameters, paths, model config
├── drone_racing/
│   ├── models/
│   │   └── backbone.py        # ResNet-18 + PoseHead + GateHead
│   ├── data/
│   │   ├── base.py            # DroneSample dataclass, collate function
│   │   ├── euroc.py           # EuRoC MAV dataset loader
│   │   ├── uzh_fpv.py         # UZH-FPV dataset loader
│   │   ├── tii_racing.py      # TII-Racing dataset with gate labels
│   │   ├── calibration.py     # Camera calibration loaders
│   │   ├── transforms.py      # Image augmentations + undistortion
│   │   └── sync.py            # Timestamp synchronization
│   ├── training/
│   │   └── phase1_perception.py   # Multi-task pretraining
│   └── rl/
│       ├── README.md          # RL setup guide
│       ├── env.py             # DCL Gymnasium environment
│       ├── obs_builders.py    # Screen capture + frozen model → obs
│       ├── actions.py         # Virtual gamepad + kill switch
│       ├── reward_functions.py    # Gate progress + smoothness
│       ├── terminal_conditions.py # Crash/timeout detection
│       └── state_setters.py   # Episode reset handler
├── scripts/
│   ├── train_perception.py    # Phase 1 training entry point
│   ├── benchmark_inference.py # Latency benchmarking
│   ├── export_onnx.py         # ONNX/TensorRT export
│   └── download_datasets.py   # Dataset download helper
├── notebooks/
│   ├── 01_visual_validation.ipynb  # Data visualization
│   ├── 02_latency_benchmark.ipynb  # Inference timing
│   └── 03_train_phase1.ipynb       # Interactive training
└── tests/
    └── test_dataloader.py
```

---

## Phase 1: Multi-Task Perception Pretraining

### Architecture

```
                    ┌─────────────────┐
   Image ──────────►│  ResNet-18      │──────► Features (512D)
                    │  Backbone       │              │
                    └─────────────────┘              │
                                                     ├──► Pose Head ──► delta_pose [6]
                                                     │    (tx, ty, tz, rx, ry, rz)
                                                     │
                                                     └──► Gate Head ──► gate_centroid [2]
                                                          (cx, cy normalized)
```

**Multi-task learning benefits:**
- Shared features help the backbone learn racing-relevant pixels
- Gate centroid provides "gate proximity" for RL observation vector
- Cuts RL convergence time by pre-training gate awareness

### Datasets

| Dataset | Samples | Gate Labels | Use Case |
|---------|---------|-------------|----------|
| EuRoC MAV | ~3k | No | General drone motion |
| UZH-FPV | ~15k+ | No | High-speed FPV flight |
| TII-Racing | ~50k+ | Yes | Racing with gates |

**Data loading features:**
- Auto-discovery: Empty sequence list loads all valid sequences
- Subsampling: `subsample_rate` for faster prototyping
- Fisheye support: Automatic equidistant lens undistortion for UZH-FPV

### Training

```python
# Multi-task loss
pose_loss = smooth_l1_loss(delta_pose_pred, delta_pose_gt)

# Gate loss only computed when labels available
if gate_visible.any():
    gate_loss = mse_loss(gate_centroid_pred, gate_centroid_gt)
    loss = pose_loss + gate_loss_weight * gate_loss
```

**Key hyperparameters (configs/default.yaml):**
```yaml
model:
  backbone: "resnet18"
  enable_gate_head: true

phase1:
  epochs: 50
  batch_size: 32
  learning_rate: 1.0e-4
  gate_loss_weight: 0.5
  early_stopping_patience: 7
```

### Inference Performance

Benchmarked on RTX 4070 (224x224 input):

| Model | Mean | P99 | Status |
|-------|------|-----|--------|
| ResNet-18 | 1.6ms | 1.7ms | PASS |
| MobileNetV3-Large | 4.0ms | 4.3ms | PASS |

Target: <5ms mean, <10ms P99

---

## Quick Start

### 1. Download Datasets

```bash
# All datasets (EuRoC + UZH-FPV + TII-Racing)
python scripts/download_datasets.py

# Individual datasets
python scripts/download_datasets.py --euroc-only
python scripts/download_datasets.py --uzh-only
python scripts/download_datasets.py --tii-racing

# Just calibration files (for existing UZH-FPV)
python scripts/download_datasets.py --calib-only
```

### 2. Run Training

**Via notebook (recommended for experimentation):**
```bash
jupyter notebook notebooks/03_train_phase1.ipynb
```

**Via script:**
```bash
python scripts/train_perception.py --config configs/default.yaml
```

### 3. Verify Results

- Checkpoints saved to `checkpoints/`
- Best model: `checkpoints/best_model.pt`
- Training history available via `trainer.get_history_df()`

---

## Reinforcement Learning

After Phase 1 pretraining, the RL system trains directly in DCL:

### Components

| File | Purpose |
|------|---------|
| `drone_racing/rl/env.py` | Gymnasium environment wrapping DCL |
| `drone_racing/rl/obs_builders.py` | Screen capture → frozen model → 2080D obs |
| `drone_racing/rl/actions.py` | Virtual Xbox 360 gamepad via uinput |
| `drone_racing/rl/reward_functions.py` | Gate progress + smoothness rewards |
| `drone_racing/rl/terminal_conditions.py` | Crash/timeout detection |
| `drone_racing/rl/state_setters.py` | Episode reset via Start button |

### Training Loop

```
1. Capture DCL screen (mss)
2. Run through frozen Phase 1 model
3. Stack 4 frames → 2080D observation
4. RL policy outputs 4D action (throttle, yaw, pitch, roll)
5. Send to virtual gamepad → DCL
6. Compute reward (gate progress, smoothness)
7. Check terminal (crash, timeout)
8. Repeat
```

### Safety Features

- **Kill Switch:** Press `Ctrl+Shift+K` to emergency stop
- **atexit handler:** Zeros all axes on exit
- **2.0s reset cooldown:** Prevents learning spawn artifacts

See `drone_racing/rl/README.md` for setup instructions.

---

## Configuration

Key config sections in `configs/default.yaml`:

```yaml
data:
  root: "../datasets"
  uzh_fpv_sequences: []      # Empty = auto-discover all
  uzh_fpv_subsample: 1       # 1 = all frames, 2 = every 2nd
  tii_racing_enabled: true
  tii_racing_subsample: 1

model:
  backbone: "resnet18"
  enable_gate_head: true     # Multi-task learning

calibration:
  undistort: true            # Lens correction
  alpha: 0.0                 # 0 = no black pixels

hardware:
  device: "cuda"
  mixed_precision: true      # FP16 for Tensor Cores
  num_workers: 4
```

---

## Dependencies

```toml
[project]
dependencies = [
    # Core ML
    "torch>=2.1.0",
    "torchvision>=0.16.0",
    "numpy>=1.24.0",
    "opencv-python>=4.8.0",

    # RL
    "gymnasium>=0.29.0",
    "stable-baselines3>=2.0.0",

    # Linux gamepad/capture
    "mss>=9.0.0",              # Screen capture
    "python-uinput>=0.11.0",   # Virtual gamepad
    "evdev>=1.6.0",            # Input device handling
    "pynput>=1.7.0",           # Kill switch hotkey

    # Utilities
    "pandas>=2.0.0",
    "pillow>=10.0.0",
    "pyyaml>=6.0",
    "tqdm>=4.65.0",
    "scipy>=1.11.0",
    "requests>=2.31.0",
]
```

---

## Verification Checklist

### Phase 1 (Perception)
- [x] Load samples from each dataset, verify shapes
- [x] Latency benchmark: ResNet-18 <5ms on RTX 4070
- [x] Fisheye undistortion for UZH-FPV
- [x] Gate head predicts centroids on TII-Racing
- [x] 50 epoch training with early stopping

### RL (DCL)
- [x] Virtual gamepad recognized by DCL
- [x] Screen capture from DCL window
- [x] Kill switch (Ctrl+Shift+K) working
- [ ] Reset via Start button working
- [ ] Full RL training loop
- [ ] Agent navigates first gate
