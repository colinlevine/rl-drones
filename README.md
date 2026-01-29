# AI Grand Prix - Autonomous Drone Racing Framework

## Overview

Build a modular 3-phase training pipeline for high-speed autonomous drone racing targeting <10ms inference on RTX 4070.

**Current Status:** Phase 1 implementation complete with multi-task learning (delta-pose + gate detection).

---

## Project Structure

```
ai-drone/
├── pyproject.toml
├── configs/
│   └── default.yaml           # Hyperparameters, paths, model config
├── drone_racing/
│   ├── models/
│   │   ├── backbone.py        # CNN backbones + GateHead for multi-task
│   │   ├── temporal.py        # Causal Transformer head (stub)
│   │   ├── fusion.py          # State vector fusion layer (stub)
│   │   └── full_model.py      # Complete racing model assembly (stub)
│   ├── data/
│   │   ├── base.py            # DroneSample dataclass, collate function
│   │   ├── euroc.py           # EuRoC MAV dataset loader
│   │   ├── uzh_fpv.py         # UZH-FPV dataset loader (auto-discovery)
│   │   ├── tii_racing.py      # TII-Racing dataset with gate labels
│   │   ├── calibration.py     # Camera calibration loaders
│   │   ├── transforms.py      # Image augmentations + undistortion
│   │   └── sync.py            # Timestamp synchronization utilities
│   └── training/
│       ├── phase1_perception.py   # Multi-task pretraining (pose + gate)
│       ├── phase2_control.py      # Behavioral cloning (stub)
│       └── phase3_racing.py       # Goal-driven fine-tuning (stub)
├── scripts/
│   ├── train_perception.py    # Entry point for Phase 1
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

## Phase 2 & 3: Future Implementation

### Phase 2: Control (Behavioral Cloning)
- Load frozen backbone from Phase 1
- Add temporal transformer head for sequence modeling
- Train on expert demonstrations: `(image_seq, state) -> action`
- Gate centroid from Phase 1 feeds into observation vector

### Phase 3: Racing (RL Fine-tuning)
- Fine-tune with goal conditioning
- Add relative gate position to state vector
- RL loop with pre-trained gate awareness for faster convergence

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
    "torch>=2.1.0",
    "torchvision>=0.16.0",
    "numpy>=1.24.0",
    "pandas>=2.0.0",
    "pillow>=10.0.0",
    "pyyaml>=6.0",
    "tqdm>=4.65.0",
    "scipy>=1.11.0",
    "requests>=2.31.0",
    "opencv-python>=4.8.0",  # For undistortion
]
```

---

## Verification Checklist

- [x] Unit test: Load samples from each dataset, verify shapes
- [x] Latency benchmark: ResNet-18 <5ms on RTX 4070
- [x] Undistortion: Fisheye correction for UZH-FPV
- [x] Multi-task: Gate head predicts centroids on TII-Racing
- [ ] Full training: 50 epochs with early stopping
- [ ] ONNX export: Verify inference parity
