# AI Grand Prix - Autonomous Drone Racing Framework

## Overview
Build a modular 3-phase training pipeline for high-speed autonomous drone racing targeting <10ms inference on RTX 4070.

---

## Project Structure

```
ai-drone/
├── pyproject.toml
├── configs/
│   └── default.yaml           # Hyperparameters, paths, model config
├── drone_racing/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── backbone.py        # CNN backbones (ResNet-18, MobileNetV3)
│   │   ├── temporal.py        # Causal Transformer head
│   │   ├── fusion.py          # State vector fusion layer
│   │   └── full_model.py      # Complete racing model assembly
│   ├── data/
│   │   ├── __init__.py
│   │   ├── base.py            # Abstract dataset interface
│   │   ├── euroc.py           # EuRoC MAV dataset loader
│   │   ├── uzh_fpv.py         # UZH-FPV dataset loader
│   │   ├── transforms.py      # Image augmentations
│   │   └── sync.py            # Timestamp synchronization utilities
│   └── training/
│       ├── __init__.py
│       ├── phase1_perception.py   # Self-supervised pretraining
│       ├── phase2_control.py      # Behavioral cloning (stub)
│       └── phase3_racing.py       # Goal-driven fine-tuning (stub)
├── scripts/
│   ├── train_perception.py    # Entry point for Phase 1
│   ├── export_onnx.py         # ONNX/TensorRT export
│   └── download_datasets.py   # Dataset download helper
└── tests/
    └── test_dataloader.py
```

---

## Phase 1: Perception Pretraining (Full Implementation)

### 1. Dataset Loaders

**EuRoC MAV Format:**
```
mav0/
├── cam0/
│   └── data/           # PNG images named by timestamp (ns)
│   └── data.csv        # timestamp, filename
├── imu0/
│   └── data.csv        # timestamp, gx, gy, gz, ax, ay, az
└── state_groundtruth_estimate0/
    └── data.csv        # timestamp, px, py, pz, qw, qx, qy, qz, vx, vy, vz, ...
```

**UZH-FPV Format:**
- Images: PNG files with nanosecond timestamps
- Ground truth: TUM format (timestamp tx ty tz qx qy qz qw)
- IMU: timestamp, angular_velocity (3), linear_acceleration (3)

**Synchronization Strategy:**
- Use ground truth timestamps as anchors
- Find nearest image within 10ms tolerance
- Interpolate IMU to image timestamps (200Hz IMU -> ~30Hz images)

### 2. Model Architecture

**Backbone (backbone.py):**
```python
class PerceptionBackbone(nn.Module):
    """Swappable CNN feature extractor."""
    def __init__(self, arch: str = "resnet18", pretrained: bool = True):
        # Returns [B, 512] feature vector for resnet18
        # Returns [B, 1280] for mobilenetv3_large
```

**Self-Supervised Pretraining Task:**
- **Input:** Single image (224x224)
- **Output:** Predict delta-pose to next frame (6-DoF: tx, ty, tz, rx, ry, rz)
- **Loss:** Smooth L1 loss on relative pose

This teaches the backbone to encode motion-relevant features without needing control labels.

### 3. Training Loop (phase1_perception.py)

```python
# Mixed precision training for RTX 4070 Tensor Cores
scaler = torch.amp.GradScaler('cuda')

for batch in dataloader:
    with torch.amp.autocast('cuda', dtype=torch.float16):
        features = backbone(images)
        delta_pose_pred = pose_head(features)
        loss = smooth_l1_loss(delta_pose_pred, delta_pose_gt)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

### 4. Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Backbone | **ResNet-18** | Good speed/accuracy tradeoff, 11M params, ~3ms inference |
| Image size | 224x224 | Standard, fits TensorRT optimizations |
| Pretraining task | Delta-pose prediction | Self-supervised, teaches motion encoding |
| Precision | FP16 mixed | Leverages Tensor Cores, 2x throughput |

---

## Phase 2 & 3: Stubs for Future Implementation

### Phase 2: Control (Behavioral Cloning)
- Load frozen backbone from Phase 1
- Add temporal transformer head
- Train on DCL game logs: `(image_seq, state) -> action`
- Dataset format TBD based on DCL export

### Phase 3: Racing
- Fine-tune full model with goal conditioning
- Add relative gate position to state vector
- Competition-specific adjustments

---

## Files to Create

### Immediate (Phase 1):
1. `pyproject.toml` - Dependencies: torch, torchvision, numpy, pandas, pillow, pyyaml, tqdm
2. `configs/default.yaml` - Training hyperparameters
3. `drone_racing/models/backbone.py` - CNN backbones with `get_features()` method
4. `drone_racing/data/base.py` - Abstract `DroneDataset` class
5. `drone_racing/data/euroc.py` - EuRoC loader with sync
6. `drone_racing/data/uzh_fpv.py` - UZH-FPV loader with sync
7. `drone_racing/data/sync.py` - Timestamp interpolation utilities
8. `drone_racing/data/transforms.py` - Augmentation pipeline
9. `drone_racing/training/phase1_perception.py` - Training loop
10. `scripts/train_perception.py` - CLI entry point

### Stubs:
11. `drone_racing/models/temporal.py` - Transformer head interface
12. `drone_racing/models/fusion.py` - State fusion interface
13. `drone_racing/models/full_model.py` - Assembly for Phase 2/3
14. `drone_racing/training/phase2_control.py` - Placeholder
15. `drone_racing/training/phase3_racing.py` - Placeholder

---

## Verification

1. **Unit test:** Load a sample from each dataset, verify shapes
2. **Training smoke test:** Run 10 iterations, verify loss decreases
3. **Export test:** Export backbone to ONNX, verify output shape
4. **Inference benchmark:** Measure backbone latency on RTX 4070 (target <5ms)

---

## Dataset Download

The `scripts/download_datasets.py` script will:
1. Download EuRoC sequences (MH_01_easy, MH_02_easy, V1_01_easy) from ASL ETH
2. Download UZH-FPV sequences (indoor_forward_3, indoor_45_2) from UZH
3. Extract to `~/datasets/euroc/` and `~/datasets/uzh_fpv/`
4. Verify checksums

Default data root: `~/datasets/` (configurable via `configs/default.yaml`)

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
    "scipy>=1.11.0",  # For quaternion/rotation utilities
    "requests>=2.31.0",  # For dataset downloads
]
```
