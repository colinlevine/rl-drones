# DCL Drone Racing RL

Reinforcement learning framework for training autonomous drone racing agents in DCL (Drone Champions League) using RLGym 2.0.

## Prerequisites

- Ubuntu Linux with X11 (tested on 22.04/24.04)
- CUDA-compatible GPU (tested with RTX 4070)
- DCL - The Game (via Steam with Proton)
- Python 3.10+

## Linux Setup

### 1. uinput Access (Virtual Gamepad)

The RL system creates a virtual Xbox 360 controller to send actions to DCL. This requires access to `/dev/uinput`:

```bash
# Create uinput group and add user
sudo groupadd -f uinput
sudo usermod -aG uinput $USER

# Create udev rule for permissions
echo 'KERNEL=="uinput", GROUP="uinput", MODE="0660"' | sudo tee /etc/udev/rules.d/99-uinput.rules

# Reload rules
sudo udevadm control --reload-rules

# IMPORTANT: Log out and back in for group changes to take effect
```

Verify access:
```bash
ls -la /dev/uinput
# Should show: crw-rw---- 1 root uinput ...
```

### 2. Window Detection Tools

Install tools for detecting and focusing the DCL window:

```bash
sudo apt install wmctrl xdotool
```

### 3. Python Dependencies

```bash
# From project root
pip install -e .

# Or install specific RL dependencies
pip install gymnasium stable-baselines3 mss python-uinput evdev pynput
```

## DCL Configuration

### Freestyle Mode Setup

1. Launch DCL via Steam (enable Proton compatibility if needed)
2. Navigate to: **Free Flight** > **Freestyle**
3. Select any track (recommend starting with simple tracks)
4. Configure camera: **FPV** mode recommended
5. **CRITICAL: Set flight mode to Acro** (see below)

### Flight Mode (IMPORTANT)

DCL must be set to **Acro Mode** for correct physics:

| DCL Mode | Throttle Behavior | Use for RL? |
|----------|-------------------|-------------|
| Arcade | Altitude-assisted | No |
| GPS | Stabilized + altitude hold | No |
| Angle | Stabilized | No |
| **Acro** | **Absolute thrust, full manual** | **Yes** |

Other modes add stabilization assist that will confuse the agent. The RL policy must learn raw control.

### Controller Binding

**Critical:** Bind the reset function to the Start button:

1. Go to: **Settings** > **Controls** > **Controller**
2. Find "Reset to Start" or "Restart"
3. Bind it to the **Start** button (or equivalent menu button)

This allows the RL system to automatically reset episodes via the virtual gamepad.

### Recommended Graphics Settings

For consistent frame capture:
- Resolution: 1920x1080 (windowed or borderless)
- V-Sync: Off (for faster frame rates)
- Graphics Quality: Medium (balance performance/visuals)

## Running Training

### Pre-Flight Checklist

Before starting training, verify:

```bash
# 1. uinput access
ls -la /dev/uinput
# Should show: crw-rw---- 1 root uinput ...

# 2. User in uinput group
groups | grep uinput

# 3. wmctrl installed
which wmctrl

# 4. Phase 1 checkpoint exists
ls checkpoints/best_model_v2.pt

# 5. DCL is running in Freestyle + Acro mode
wmctrl -l | grep -i dcl
```

### Resolution Handling

The RL environment automatically handles resolution conversion:
```
DCL window (any resolution) → mss capture → resize to 384×384 → model inference
```
No manual configuration needed. Run DCL at any resolution (1080p recommended for performance).

### Quick Start

```bash
# Ensure DCL is running in Freestyle + Acro mode first!
python scripts/train_rl.py --checkpoint checkpoints/best_model_v2.pt
```

### Training with Options

```bash
# Custom timesteps and checkpoint
python scripts/train_rl.py --timesteps 500000 --checkpoint checkpoints/best_model_v2.pt

# Resume from previous run
python scripts/train_rl.py --resume checkpoints/rl_checkpoints/ppo_drone_100000_steps.zip

# Verbose logging (shows gate passes, curriculum changes)
python scripts/train_rl.py --checkpoint checkpoints/best_model_v2.pt -v
```

### Training Time Tracking

Training time is automatically persisted across pause/resume sessions. The `TimeTrackingCallback` saves cumulative wall-clock time to `checkpoints/rl_checkpoints/training_metadata.json`:

```json
{
  "elapsed_time_seconds": 3661.5,
  "elapsed_time_hours": 1.02,
  "num_timesteps": 50000,
  "last_updated": "2026-01-29 14:30:00"
}
```

When resuming training with `--resume`, prior elapsed time is automatically loaded and accumulated.

### Curriculum Learning

The `CurriculumCallback` automatically advances through 4 training stages based on success rate:

| Stage | v_max | Hinge | Description |
|-------|-------|-------|-------------|
| 1 | 10 m/s | 0.75 | Discovery - learn to look at gates |
| 2 | 15 m/s | 0.85 | Refinement - moderate banking |
| 3 | 20 m/s | 0.90 | High speed - near race pace |
| 4 | None | 0.95 | Superhuman - no limits |

- Advances when success_rate > 80% (at least 1 gate per episode)
- Saves checkpoint on each stage advancement (`ppo_stage2.zip`, etc.)
- Logs `curriculum/stage`, `curriculum/success_rate`, `curriculum/gates_per_episode` to TensorBoard

## Evaluation

Run deterministic evaluation with `torch.compile` + BF16 autocast:

```bash
# Basic evaluation (10 episodes)
python scripts/eval_rl.py --checkpoint checkpoints/rl_checkpoints/ppo_drone_500000_steps.zip

# More episodes with verbose output
python scripts/eval_rl.py --checkpoint ... --episodes 50 -v

# With latency benchmark and JSON output
python scripts/eval_rl.py --checkpoint ... --episodes 20 --benchmark-latency --output results.json
```

**Metrics collected:**
- Episode reward (mean, std, min, max)
- Episode length
- Gates passed
- Success rate
- Inference latency (P50, P95, P99) with `--benchmark-latency`

### Verify Gamepad Connection

Test that the virtual gamepad is recognized:
```bash
# List input devices
ls /dev/input/js*

# Monitor gamepad events (in another terminal)
jstest /dev/input/js0
```

## Kill Switch

**Emergency Stop: Press `Ctrl+Shift+K`**

This immediately:
- Zeroes all control axes (stops drone movement)
- Releases all virtual buttons
- Exits the training script

Use this if the drone behaves unexpectedly or you need to regain manual control.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    Training Loop (SB3)                       │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                  DroneRacingEnv (Gymnasium)                  │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────┐ │
│  │ ObsBuilder  │  │ RewardCalc   │  │ TerminalConditions  │ │
│  │ (screen+    │  │ (gate prog,  │  │ (crash, timeout)    │ │
│  │  pose hist) │  │  smoothness) │  │                     │ │
│  └─────────────┘  └──────────────┘  └─────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
        │                                       │
        ▼                                       ▼
┌───────────────────┐               ┌───────────────────────┐
│  Screen Capture   │               │  LinuxGamepadHandler  │
│  (mss)            │               │  (python-uinput)      │
└───────────────────┘               └───────────────────────┘
        │                                       │
        ▼                                       ▼
┌─────────────────────────────────────────────────────────────┐
│                    DCL (via Steam/Proton)                    │
└─────────────────────────────────────────────────────────────┘
```

## Troubleshooting

### "Cannot access /dev/uinput"

1. Verify uinput module is loaded: `lsmod | grep uinput`
2. Load if missing: `sudo modprobe uinput`
3. Verify group membership: `groups` should show `uinput`
4. Check udev rule exists: `cat /etc/udev/rules.d/99-uinput.rules`
5. **Did you log out and back in after adding to group?**

### DCL Doesn't Detect Gamepad

1. Check device exists: `ls /dev/input/js*`
2. Verify with jstest: `jstest /dev/input/js0`
3. In DCL, go to Settings > Controls and check for "rl-drones Virtual Xbox 360"
4. Try restarting DCL after the virtual gamepad is created

### Screen Capture Shows Black/Wrong Window

1. Ensure DCL window is visible and not minimized
2. Check window title matches expected pattern: `wmctrl -l`
3. For multi-monitor setups, verify correct monitor index in config

### Reset Not Working

1. Verify Start button is bound to "Reset to Start" in DCL settings
2. Test manually: `jstest /dev/input/js0` and press virtual Start
3. Check logs for "Reset button pressed" messages

### High CPU/GPU Usage

1. Reduce screen capture resolution in config
2. Lower DCL graphics settings
3. Increase step delay if not time-critical

### Training Diverges / Agent Spins in Circles

1. Check reward function weights
2. Verify observation normalization
3. Ensure pose history is being populated correctly
4. Try reducing learning rate

## Files

All modules live under `rl_drones/rl/`:

| File | Description |
|------|-------------|
| `rl_drones/rl/env.py` | Main Gymnasium environment (`DroneRacingEnv`, `make_env`, `make_env_v2`) |
| `rl_drones/rl/obs_builders.py` | V1 observation builder (2080D stacked screen + pose) |
| `rl_drones/rl/obs_builders_v2.py` | V2 observation builder (150D hybrid state + corner caching) |
| `rl_drones/rl/rewards.py` | V1 reward calculation (`RacingReward`) |
| `rl_drones/rl/rewards_v2.py` | V2 SOTA reward calculation (`RacingRewardV2`: hinge, progress, smoothness, curriculum) |
| `rl_drones/rl/terminal_conditions.py` | Episode termination logic (`EndCondition`) |
| `rl_drones/rl/actions.py` | Virtual gamepad handler (`LinuxGamepadHandler`) |
| `rl_drones/rl/state_setters.py` | Episode reset mechanism (`DCLResetter`) |
| `rl_drones/rl/mhc_policy.py` | mHC policy and value networks (`mHCPolicyNetwork`, `mHCValueNetwork`, Sinkhorn-Knopp) |
| `rl_drones/rl/bc_policy.py` | Behavioral cloning mHC policy wrapper (`BCPolicy`, `load_bc_policy`) |
| `rl_drones/rl/custom_policy.py` | SB3-compatible `mHCActorCriticPolicy` wrapper and `load_ppo_checkpoint()` helper |

## Scripts

| Script | Description |
|--------|-------------|
| `scripts/eval_bc.py` | Evaluate BC policy in DCL |
| `scripts/train_rl.py` | PPO training with BC warm-start and curriculum |
| `scripts/eval_rl.py` | Deterministic evaluation with torch.compile + BF16 |

## Architecture

Both BC and RL use mHC (Manifold-constrained Hyper-Connection) policy:
- 150D input → mHC (4 streams × 3 layers × 256D) → 4D action
- Sinkhorn-Knopp for doubly stochastic stream mixing
- torch.compile required for inference (<0.15ms)

Key classes:
- `BCPolicy`: mHC policy wrapper for behavioral cloning
- `mHCActorCriticPolicy`: SB3-compatible mHC policy for PPO training
- `mHCPolicyNetwork`: Core mHC network (shared by both)

## Behavioral Cloning

Train an mHC policy to imitate human pilots before RL training:

```bash
# 1. Train BC policy on TII piloted flights
jupyter notebook notebooks/04_behavioral_cloning.ipynb

# 2. Evaluate BC policy in DCL (optional)
python scripts/eval_bc.py

# 3. Train RL with mHC + BC warm-start (automatically loads BC weights)
python scripts/train_rl.py
```

The BC policy provides a better initialization than random weights, leading to faster RL convergence.

BC → RL weight mapping: `mhc.*` → `policy_net.*`

For deployment (ONNX export, TensorRT, real drone), see the main README.
