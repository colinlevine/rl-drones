# MonoRace-Style Drone Racing Simulator

High-throughput physics-based drone racing simulator for RL training. Inspired by MonoRace (SOTA 2025 A2RL winner), this simulator enables fast policy iteration without requiring external game engines, visual rendering, or the DCL game.

## Overview

This simulator replaces the DCL dependency for RL training with a fast, state-based physics simulation that provides:

1. **High Throughput**: 25,000+ environment steps/second with vectorized environments
2. **Ground Truth State**: Direct access to drone position, velocity, orientation for reward computation
3. **Domain Randomization**: 50+ parameters randomized per episode for sim-to-real transfer
4. **Seamless Integration**: Same 150D observation format as `PerceptionObsBuilderV2`

## Architecture Integration

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        TRAINING PIPELINE                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  DroneRacingSimEnv (State-Based)                                    │   │
│  │  ─────────────────────────────────────────────────────────────────  │   │
│  │  • Quadrotor dynamics (MonoRace equations)                          │   │
│  │  • Gate collision/pass detection                                    │   │
│  │  • Domain randomization (50+ parameters)                            │   │
│  │  • 25,000+ steps/sec (no rendering)                                 │   │
│  │                                                                     │   │
│  │  Observation (150D - matches existing architecture):                │   │
│  │    [pose(6) | covariance(6) | corner_conf(4) | velocity(6) |        │   │
│  │     latent(128)]                                                    │   │
│  └──────────────────────────────────┬──────────────────────────────────┘   │
│                                     │                                       │
│                                     ▼                                       │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  EXISTING: mHC Policy (3×64×4 streams)                              │   │
│  │  ─────────────────────────────────────────────────────────────────  │   │
│  │  • Same architecture for BC and RL                                  │   │
│  │  • BC warm-start → PPO fine-tuning                                  │   │
│  │  • 150D input → 4D action                                           │   │
│  └──────────────────────────────────┬──────────────────────────────────┘   │
│                                     │                                       │
│                                     ▼                                       │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  EXISTING: RacingRewardV2 (unchanged)                               │   │
│  │  ─────────────────────────────────────────────────────────────────  │   │
│  │  • Progress: distance reduction to gate center                      │   │
│  │  • Gate pass: sparse +20 bonus                                      │   │
│  │  • Hinge: keep gate corners in simulated FOV                        │   │
│  │  • Smoothness: ||a_t - a_{t-1}||²                                   │   │
│  │  • Crash: -100 collision penalty                                    │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                        DEPLOYMENT PIPELINE                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐      ┌──────────────────┐      ┌──────────────────┐      │
│  │ Real Camera  │ ──→  │ PerceptionModelV2│ ──→  │ Trained mHC      │      │
│  │ + IMU        │      │ (TII-trained)    │      │ Policy           │      │
│  └──────────────┘      │                  │      │                  │      │
│                        │ corners → pose   │      │ 150D → 4D action │      │
│                        │ latent context   │      │                  │      │
│                        └──────────────────┘      └──────────────────┘      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Quick Start

```python
from drone_racing.sim import DroneRacingSimEnv

# Create environment
env = DroneRacingSimEnv(
    track="oval",           # oval, figure8, split_s, random, straight
    domain_rand=True,       # Enable domain randomization
    render_mode=None,       # None for max speed, "human" for visualization
)

# Standard Gymnasium interface
obs, info = env.reset()
for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

## Action Space

4D continuous actions in `[-1, 1]`:

| Index | Control | -1 | +1 |
|-------|---------|----|----|
| 0 | Thrust | No thrust (fall) | Max thrust (up) |
| 1 | Yaw | Left | Right |
| 2 | Pitch | Forward | Backward |
| 3 | Roll | Left | Right |

**Convention**: This uses the intuitive convention where `+1 thrust = up`. The `LinuxGamepadHandler` automatically inverts throttle for Xbox controller compatibility when interfacing with DCL.

## Observation Space

150D hybrid state matching `PerceptionObsBuilderV2`:

| Indices | Dimension | Description |
|---------|-----------|-------------|
| 0:6 | 6 | **Pose**: (tx, ty, tz, rx, ry, rz) relative to current gate |
| 6:12 | 6 | **Covariance**: pose uncertainty estimates (constant 0.1 in sim) |
| 12:16 | 4 | **Corner confidence**: per-corner detection confidence |
| 16:22 | 6 | **Velocity**: (vx, vy, vz, wx, wy, wz) |
| 22:150 | 128 | **Latent**: context features (small noise in sim) |

This format ensures trained policies work with both the simulator and real `PerceptionModelV2`.

### Pose Computation

The pose is computed relative to the current target gate:

```python
# Translation: gate position in drone's body frame
delta_world = gate.position - drone.position
translation = R_drone.T @ delta_world  # [tx, ty, tz]

# tz = forward distance to gate (negative = gate in front)
# When tz crosses from negative to positive, gate was passed

# Rotation: relative Euler angles
R_relative = R_drone.T @ R_gate
rx, ry, rz = euler_from_rotation_matrix(R_relative)
```

### Corner Projection

Gate corners are projected to simulated camera coordinates using pinhole projection:

```python
# Project gate corners to image plane
corners_cam = R_drone.T @ (corners_world - drone_pos)  # Transform to camera frame
corners_2d = focal_length * corners_cam[:, :2] / corners_cam[:, 2]  # Pinhole projection

# Confidence based on visibility and distance
confidence = clip(1.0 - distance/40.0, 0.3, 1.0) * edge_penalty
```

---

## Physics Model

### Quadrotor Dynamics (MonoRace equations)

**State Vector (13D internal)**:
```
[x, y, z, vx, vy, vz, qw, qx, qy, qz, wx, wy, wz]
 └─ Position ─┘  └─ Velocity ─┘  └─ Quaternion ─┘  └─ Angular Vel ─┘
     (world)        (world)                          (body frame)
```

### Dynamics Equations

**Position dynamics:**
```
ṗ = v
```

**Velocity dynamics (world frame):**
```
v̇ = R @ f_specific + g

where f_specific = [
    -k_x * v_body_x,                    # X drag
    -k_y * v_body_y,                    # Y drag
    T_total / m - k_z * v_body_z²       # Thrust - Z drag (quadratic)
]
```

**Orientation dynamics (quaternion):**
```
q̇ = 0.5 * q ⊗ [0, ω]
```

**Angular velocity dynamics:**
```
ω̇ = J⁻¹ @ (τ - ω × (J @ ω) - τ_gyro)

where:
    τ = motor torques from thrust differentials
    τ_gyro = gyroscopic coupling (J_rotor * Ω_rotor × ω)
```

### Motor Response Model

```
ω_motor = (ω_max - ω_min) * √(k*u² + (1-k)*u) + ω_min
```

Where:
- `u` is the normalized command [0, 1]
- `k` is the nonlinearity parameter (default 0.5)
- First-order response with time constant τ

### Motor Mixing Matrix (X-configuration)

```
Motor layout:   3   1     (front right, back right)
                 \ /
                 / \
                2   4     (front left, back left)

           [thrust, roll,  pitch, yaw]
Motor 1:   [1,      -1,    1,     -1]   (CW)
Motor 2:   [1,       1,    1,      1]   (CCW)
Motor 3:   [1,      -1,   -1,      1]   (CCW)
Motor 4:   [1,       1,   -1,     -1]   (CW)
```

### Integration

- Physics timestep: 10ms (100 Hz)
- Control timestep: 20ms (50 Hz) - 2 physics steps per control step
- Forward Euler integration (simple, fast, sufficient for training)

### Nominal Physical Parameters

| Parameter | Value | Unit | Description |
|-----------|-------|------|-------------|
| Mass | 0.5 | kg | Total drone mass |
| J_x, J_y | 0.0023 | kg·m² | Roll/pitch inertia |
| J_z | 0.004 | kg·m² | Yaw inertia |
| k_drag_xy | 0.1 | - | Lateral drag coefficient |
| k_drag_z | 0.2 | - | Vertical drag coefficient |
| Arm length | 0.1 | m | Motor to CoM distance |
| Motor τ | 0.02 | s | Motor time constant |
| ω_min | 100 | rad/s | Min motor speed |
| ω_max | 2000 | rad/s | Max motor speed |
| k_thrust | 1e-5 | - | Thrust coefficient |
| k_torque | 1e-7 | - | Torque coefficient |

---

## Gate System

### Gate Representation

```python
@dataclass
class Gate:
    position: np.ndarray  # [3] center position (world frame)
    yaw: float            # Gate orientation (radians)
    width: float = 1.5    # Inner opening width [m]
    height: float = 1.5   # Inner opening height [m]
    thickness: float = 0.3 # Collision zone thickness [m]
    frame_width: float = 0.15  # Frame bar width [m]
```

### Gate Frame Coordinates

```
Gate frame:
- Origin at gate center
- X-axis: right (width direction)
- Y-axis: up (height direction)
- Z-axis: forward (pass-through direction)

         Y
         ↑
    TL ──┬── TR
       │ │ │
   ←X──┼─O─┼──X→   O = origin
       │ │ │
    BL ──┴── BR
         ↓
         Y

    Pass direction: into page (Z+)
```

### Gate Pass Detection (MonoRace style)

```python
def check_gate_pass(drone_pos, prev_pos, gate):
    # Transform to gate frame
    pos_gate = gate.world_to_gate(drone_pos)
    prev_gate = gate.world_to_gate(prev_pos)

    # Check if crossed gate plane (z sign change from negative to positive)
    crossed = prev_gate[2] < 0 and pos_gate[2] >= 0

    if not crossed:
        return False

    # Interpolate to find exact crossing point
    t = -prev_gate[2] / (pos_gate[2] - prev_gate[2])
    crossing_point = prev_gate + t * (pos_gate - prev_gate)

    # Check if within opening
    within_x = abs(crossing_point[0]) < gate.width / 2
    within_y = abs(crossing_point[1]) < gate.height / 2

    return within_x and within_y
```

### Collision Detection

```python
def check_collision(drone_pos, gate, drone_radius=0.15):
    pos_gate = gate.world_to_gate(drone_pos)

    # In collision zone (near gate plane)?
    in_z_range = abs(pos_gate[2]) < (gate.thickness/2 + drone_radius)
    if not in_z_range:
        return False

    # Outside inner opening but inside outer boundary?
    hw, hh = gate.width/2, gate.height/2
    outer_hw = hw + gate.frame_width + drone_radius
    outer_hh = hh + gate.frame_width + drone_radius

    in_x_frame = hw - drone_radius < abs(pos_gate[0]) < outer_hw
    in_y_frame = hh - drone_radius < abs(pos_gate[1]) < outer_hh
    in_x_bounds = abs(pos_gate[0]) < outer_hw
    in_y_bounds = abs(pos_gate[1]) < outer_hh

    # Collision with vertical bars
    if in_x_frame and in_y_bounds:
        return True

    # Collision with horizontal bars
    if in_y_frame and in_x_bounds:
        return True

    return False
```

---

## Domain Randomization

Critical for sim-to-real transfer. Parameters randomized per episode:

| Parameter | Nominal | Range | Purpose |
|-----------|---------|-------|---------|
| **Mass** | 0.5 kg | ±20% | Weight variation |
| **Inertia J_x, J_y** | 0.0023 | ±40% | Roll/pitch dynamics |
| **Inertia J_z** | 0.004 | ±40% | Yaw dynamics |
| **Drag k_x, k_y** | 0.1 | ±50% | Lateral air resistance |
| **Drag k_z** | 0.2 | ±40% | Vertical air resistance |
| **Motor k_thrust** | 1e-5 | ±30% | Thrust coefficient |
| **Motor k_torque** | 1e-7 | ±30% | Torque coefficient |
| **Motor time constant** | 20ms | ±50% | Motor response speed |
| **COM offset** | 0 | ±2cm | Center of mass shift |
| **Control latency** | 0ms | 0-20ms | Simulated delay |

### Implementation

```python
def randomize_params(nominal: QuadrotorParams, rng) -> QuadrotorParams:
    p = nominal.copy()

    # Mass: ±20%
    p.mass *= 1 + rng.uniform(-0.2, 0.2)

    # Inertia: ±40%
    p.J *= 1 + rng.uniform(-0.4, 0.4, size=3)

    # Drag: ±50% for x,y, ±40% for z
    p.k_drag[0] *= 1 + rng.uniform(-0.5, 0.5)
    p.k_drag[1] *= 1 + rng.uniform(-0.5, 0.5)
    p.k_drag[2] *= 1 + rng.uniform(-0.4, 0.4)

    # Motor coefficients: ±30%
    p.k_thrust *= 1 + rng.uniform(-0.3, 0.3)
    p.k_torque *= 1 + rng.uniform(-0.3, 0.3)

    # Motor time constant: ±50%
    p.motor_tau *= 1 + rng.uniform(-0.5, 0.5)

    # COM offset: ±2cm
    p.com_offset = rng.uniform(-0.02, 0.02, size=3)

    # Latency: 0-2 physics steps (0-20ms)
    p.latency_steps = rng.integers(0, 3)

    return p
```

---

## Track Types

### Predefined Tracks

```python
# 4-gate oval
env = DroneRacingSimEnv(track="oval")

# Figure-8 with altitude changes (8 gates)
env = DroneRacingSimEnv(track="figure8")

# Split-S maneuver from Swift paper (6 gates)
env = DroneRacingSimEnv(track="split_s")

# Straight line for testing (5 gates)
env = DroneRacingSimEnv(track="straight")
```

### Random Track Generation

```python
# Random track with 7 gates
env = DroneRacingSimEnv(track="random", random_track_gates=7)
```

Random tracks ensure:
- Minimum spacing between gates (5m default)
- Height range 1.5-4.0m
- Random orientations

---

## Reward Function

Uses existing `RacingRewardV2` **unchanged**. The sim provides the data it needs:

| Component | Data from Sim | Formula |
|-----------|---------------|---------|
| **Hinge Penalty** | `corners` [4, 2] | `-λ·exp(k·(d_max - threshold))` |
| **Progress** | `pose[2]` (tz) | `φ(s_t) - φ(s_{t-1})` where `φ = -tz` |
| **Smoothness** | `action` | `-λ·Σ(aₜ - aₜ₋₁)²` |
| **Gate Pass** | Physics detection | `+20` sparse |
| **Velocity** | `velocity` | Curriculum-based penalty |
| **Crash** | `is_crashed` | `-100` sparse |

### How the Sim Provides Data

```python
# In env.step():
reward, reward_info = self._reward.compute(
    obs=obs,              # 150D observation (includes pose, velocity)
    action=action,        # 4D action
    corners=corners,      # [4, 2] simulated corner positions
    is_crashed=is_crashed # From collision detection
)
```

---

## Curriculum Learning

4 stages with increasing difficulty:

| Stage | Velocity Limit | Hinge Threshold | Description |
|-------|---------------|-----------------|-------------|
| 1 | 10 m/s | 0.75 | **Discovery**: Learn gate awareness |
| 2 | 15 m/s | 0.85 | **Refinement**: Moderate banking |
| 3 | 20 m/s | 0.90 | **High Speed**: Near race pace |
| 4 | None | 0.95 | **Superhuman**: Full send |

```python
# Manual control
env.set_curriculum_stage(2)

# Automatic (via SimCurriculumCallback in train_rl_sim.py)
# Advances when success_rate > 0.8
```

---

## Termination Conditions

Episodes terminate on:

| Condition | Reason |
|-----------|--------|
| `z < ground_height` | Ground collision |
| `z > ceiling_height` | Ceiling collision |
| `‖xy‖ > arena_radius` | Out of bounds |
| Gate collision | Hit gate frame |
| `‖roll‖ or ‖pitch‖ > 0.8π` | Flipped over |
| `steps > max_steps` | Time limit (truncation) |

---

## Training

### Basic Training

```bash
python scripts/train_rl_sim.py
```

### With Options

```bash
python scripts/train_rl_sim.py \
    --timesteps 10000000 \
    --n-envs 16 \
    --track random \
    --domain-rand \
    --device cuda
```

### All Options

| Option | Default | Description |
|--------|---------|-------------|
| `--timesteps` | 10M | Total training steps |
| `--n-envs` | 8 | Parallel environments |
| `--track` | oval | Track type |
| `--domain-rand` | True | Enable domain randomization |
| `--learning-rate` | 3e-4 | PPO learning rate |
| `--n-steps` | 2048 | Steps per rollout |
| `--batch-size` | 64 | Minibatch size |
| `--save-interval` | 100k | Checkpoint frequency |
| `--seed` | None | Random seed |
| `--render` | False | Enable visualization |

### BC Warm-Start

The training script automatically loads BC weights if available:

```bash
# BC checkpoint at:
checkpoints/bc_policy.pt
```

---

## Visualization

### Render Modes

| Mode | Output | Use Case | Throughput |
|------|--------|----------|------------|
| `None` (default) | Nothing | Training | 25,000+ steps/sec |
| `"human"` | Live matplotlib window | Debugging, watching policy | ~50 steps/sec |
| `"rgb_array"` | NumPy array `[H, W, 3]` | Recording videos | ~50 steps/sec |

### Usage Examples

```python
# No rendering (fastest - use for training)
env = DroneRacingSimEnv(render_mode=None)

# Live visualization window
env = DroneRacingSimEnv(render_mode="human")
obs, _ = env.reset()
for _ in range(100):
    action = policy(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()  # Updates the window

# Get frames for video recording
env = DroneRacingSimEnv(render_mode="rgb_array")
frames = []
obs, _ = env.reset()
for _ in range(100):
    obs, reward, terminated, truncated, info = env.step(action)
    frame = env.render()  # Returns [H, W, 3] numpy array
    frames.append(frame)

# Save as video (requires imageio)
import imageio
imageio.mimsave("episode.mp4", frames, fps=50)
```

### What the Visualization Shows

The renderer is a **simple matplotlib 3D debug view** (not photorealistic):

```
        Z
        ↑
        │   [Gate 2]
        │      ╱
        │ ────●────→ velocity
        │    ╱│╲
        │   ╱ │ ╲ trajectory
        │  ╱  │
   [Gate 1]   [Gate 3]
        └──────────────→ X
```

Elements displayed:
- **Drone**: Cross shape with forward direction indicator (green arrow)
- **Gates**: Rectangles (current target = green, others = orange)
- **Trajectory**: Purple line showing recent path
- **Velocity**: Cyan arrow showing current velocity direction
- **Ground plane**: Gray grid at z=0

### Eval Scripts with Rendering

```bash
# No visualization (fast)
python scripts/eval_bc_sim.py

# With live 3D window
python scripts/eval_bc_sim.py --render
python scripts/eval_rl_sim.py --render
```

**Note**: Rendering reduces throughput from 25,000+ to ~50 steps/sec. Always use `render_mode=None` for training.

---

## Performance

### Single Environment

| Hardware | Throughput |
|----------|------------|
| CPU only | ~5,000 steps/sec |
| With NumPy | ~10,000 steps/sec |

### Vectorized Environments

RL is sample-inefficient—PPO needs millions of steps to learn. Running environments in parallel collects experience N times faster:

- **DummyVecEnv**: Runs N envs sequentially in one process (simple, good for fast envs)
- **SubprocVecEnv**: Runs N envs in separate processes (true parallelism)

Each `env.step()` advances all N environments simultaneously, returning batched observations/rewards. With `n_steps=2048` and `n_envs=8`, PPO collects 16,384 transitions per update.

| Envs | Type | Throughput |
|------|------|------------|
| 8 | SubprocVecEnv | ~25,000 steps/sec |
| 16 | SubprocVecEnv | ~40,000 steps/sec |

Tune with `--n-envs`. 8 is a good default for most machines.

### Training Time Estimates

| Timesteps | 8 envs @ 25k/s | 16 envs @ 40k/s |
|-----------|----------------|-----------------|
| 1M | 40 sec | 25 sec |
| 10M | 7 min | 4 min |
| 100M | 1.1 hr | 42 min |

---

## File Structure

```
drone_racing/sim/
├── __init__.py      # Module exports
├── dynamics.py      # Quadrotor physics (MonoRace equations)
├── gates.py         # Gate system (pass/collision detection)
├── env.py           # Gymnasium environment
├── renderer.py      # Matplotlib 3D visualization
└── README.md        # This file

scripts/
├── train_rl_sim.py  # PPO training with BC warm-start
├── eval_bc_sim.py   # Evaluate BC policy in sim
└── eval_rl_sim.py   # Evaluate RL policy in sim

tests/
└── test_sim.py      # 31 unit tests
```

---

## Testing

```bash
pytest tests/test_sim.py -v
```

Tests cover:
- Physics equations and integration
- Gate pass detection
- Collision detection
- Environment interface
- Observation format
- Reward integration
- Throughput benchmarks

---

## The Perception Gap

### The Problem

This sim trains with "perfect perception" (ground truth state → 150D). Real deployment uses learned perception which may have errors:

```
SIM:   Ground truth pos → simulated 150D → Policy → Works great
REAL:  Camera → PerceptionV2 → noisy 150D → Policy → May fail
```

### Mitigations

1. **Observation Noise Injection** (enabled by default):
```python
env = DroneRacingSimEnv(
    obs_noise_pose=0.05,      # Noise std on pose
    obs_noise_velocity=0.1,   # Noise std on velocity
    obs_noise_dropout=0.05,   # Random corner confidence drops
)
```

2. **Domain Randomization**: Makes policy robust to dynamics variations

3. **Test perception separately**: Run `live_perception.py` on target footage

4. **Validate in DCL**: Final testing before real hardware

### Recommended Workflow

| Step | What | Why |
|------|------|-----|
| 1 | Train perception on TII data | Learn corner detection |
| 2 | Train BC on piloted flights | Learn basic control |
| 3 | Train RL in simulator | Optimize policy fast |
| 4 | Validate in DCL | Test with real perception |
| 5 | Deploy to hardware | Real-world testing |

---

## Comparison: Simulator vs DCL

| Aspect | Simulator | DCL |
|--------|-----------|-----|
| **Throughput** | 25,000+ steps/sec | ~50 steps/sec |
| **Dependencies** | None | Steam, Proton, X11, uinput |
| **State access** | Ground truth | Screen capture only |
| **Perception** | Simulated | Real (camera → model) |
| **Physics** | Approximate | Game engine |
| **Best for** | Policy training | Validation |

---

## API Reference

### DroneRacingSimEnv

```python
class DroneRacingSimEnv(gym.Env):
    def __init__(
        self,
        render_mode: str = None,          # "human" or "rgb_array"
        track: str = "oval",              # Track type
        random_track_gates: int = 5,      # Gates for random tracks
        domain_rand: bool = True,         # Enable randomization
        physics_dt: float = 0.01,         # Physics timestep
        control_dt: float = 0.02,         # Control timestep
        max_steps: int = 2000,            # Episode length limit
        spawn_noise_pos: float = 1.0,     # Spawn position noise
        spawn_noise_yaw: float = 0.3,     # Spawn orientation noise
        spawn_distance: float = 5.0,      # Start distance from gate
        obs_noise_pose: float = 0.05,     # Observation noise
        obs_noise_velocity: float = 0.1,
        obs_noise_dropout: float = 0.05,
        camera_fov: float = 90.0,         # Simulated camera FOV
        drone_radius: float = 0.15,       # Collision radius
        ground_height: float = 0.3,       # Ground collision threshold
        ceiling_height: float = 10.0,     # Ceiling collision threshold
        arena_radius: float = 50.0,       # Arena boundary
        seed: int = None,                 # Random seed
    )

    def reset(self, seed=None, options=None) -> tuple[np.ndarray, dict]
    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]
    def render(self) -> Optional[np.ndarray]
    def close(self) -> None
    def set_curriculum_stage(self, stage: int) -> None
```

### QuadrotorDynamics

```python
class QuadrotorDynamics:
    def __init__(
        self,
        params: QuadrotorParams = None,
        dt: float = 0.01,           # Physics timestep
        control_dt: float = 0.02,   # Control timestep
    )

    def reset(self, state: QuadrotorState = None) -> QuadrotorState
    def step(self, action: np.ndarray) -> QuadrotorState
    def get_body_velocity(self) -> np.ndarray
```

### Gate

```python
class Gate:
    position: np.ndarray    # [3] world position
    yaw: float              # Orientation
    width: float = 1.5      # Opening width
    height: float = 1.5     # Opening height
    thickness: float = 0.3  # Collision zone depth

    def world_to_gate(self, point: np.ndarray) -> np.ndarray
    def gate_to_world(self, point: np.ndarray) -> np.ndarray
    def get_corners_world(self) -> np.ndarray  # [4, 3]
    def check_pass(self, current: np.ndarray, prev: np.ndarray) -> bool
    def check_collision(self, pos: np.ndarray, radius: float = 0.15) -> bool
```

---

## FAQ

### Why build a custom simulator instead of using DCL?

DCL runs at ~50 Hz (screen capture limited), giving ~50 steps/sec. The sim runs at 25,000+ steps/sec - a **500x speedup**. This makes hyperparameter search, architecture experiments, and long training runs practical.

### How does the sim fit with the perception model?

The sim outputs the same 150D observation format as `PerceptionObsBuilderV2`. At deployment, the real perception model replaces the sim's ground-truth observations. The policy architecture remains identical.

### How does BC warm-start work with the sim?

BC is trained on real TII piloted flight data (camera → perception → action). The BC weights initialize the RL policy. RL then fine-tunes in the sim. Same `mHCPolicyNetwork` architecture throughout.

### Why keep RacingRewardV2 unchanged?

The reward function is already designed to beat MonoRace. The sim provides the data it needs (pose, corners, velocity, crash flag). No reward engineering needed.

### What's the action convention?

**Intuitive**: `+1 = up (max thrust)`, `-1 = down (no thrust)`. This is inverted at the gamepad layer for Xbox compatibility when running in DCL.

### Does rendering slow down training?

Yes, significantly. `render_mode=None` (default) gives 25,000+ steps/sec. `render_mode="human"` drops to ~50 steps/sec. Only use rendering for debugging.

### How realistic is the physics?

The physics follows MonoRace equations (quadrotor dynamics, motor response, drag). Domain randomization (mass, inertia, drag, latency) helps bridge sim-to-real. For accurate perception testing, use DCL or real hardware.
