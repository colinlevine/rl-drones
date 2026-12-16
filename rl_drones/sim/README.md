# MonoRace-Style Drone Racing Simulator

GPU-accelerated physics-based drone racing simulator for RL training. Inspired by MonoRace (SOTA 2025 A2RL winner), this simulator enables fast policy iteration without requiring external game engines, visual rendering, or the DCL game.

## Overview

This simulator replaces the DCL dependency for RL training with a fast, GPU-batched physics simulation that provides:

1. **High Throughput**: ~50k PPO training steps/sec with 8192 envs (1B steps in ~5.5 hours)
2. **Ground Truth State**: Direct access to drone position, velocity, orientation for reward computation
3. **GPU-Batched Physics**: All physics computed on GPU with PyTorch
4. **Seamless Integration**: Same 150D observation format as `PerceptionObsBuilderV2`

## Architecture Integration

```
+-----------------------------------------------------------------------------+
|                        TRAINING PIPELINE                                    |
+-----------------------------------------------------------------------------+
|                                                                             |
|  +---------------------------------------------------------------------+   |
|  |  DroneRacingSimEnv (GPU-Batched)                                    |   |
|  |  -----------------------------------------------------------------  |   |
|  |  * Quadrotor dynamics (MonoRace equations, GPU-batched)             |   |
|  |  * Gate collision/pass detection (batched)                          |   |
|  |  * ~50k PPO training steps/sec with 8192 envs                       |   |
|  |                                                                     |   |
|  |  Observation (150D - matches existing architecture):                |   |
|  |    [pose(6) | covariance(6) | corner_conf(4) | velocity(6) |        |   |
|  |     latent(128)]                                                    |   |
|  +----------------------------------+----------------------------------+   |
|                                     |                                       |
|                                     v                                       |
|  +---------------------------------------------------------------------+   |
|  |  EXISTING: mHC Policy (3x64x4 streams)                              |   |
|  |  -----------------------------------------------------------------  |   |
|  |  * Same architecture for BC and RL                                  |   |
|  |  * BC warm-start -> PPO fine-tuning                                 |   |
|  |  * 150D input -> 4D action                                          |   |
|  +----------------------------------+----------------------------------+   |
|                                     |                                       |
|                                     v                                       |
|  +---------------------------------------------------------------------+   |
|  |  GPU-Batched Racing Reward (tuned from RacingRewardV2)              |   |
|  |  -----------------------------------------------------------------  |   |
|  |  * Progress: 10x distance reduction to gate center                  |   |
|  |  * Velocity: 0.5x velocity component toward gate                    |   |
|  |  * Gate pass: sparse +50 bonus                                      |   |
|  |  * Smoothness: -0.05 * ||a_t - a_{t-1}||^2                          |   |
|  |  * Crash: -50 collision penalty                                     |   |
|  +---------------------------------------------------------------------+   |
|                                                                             |
+-----------------------------------------------------------------------------+
```

## Quick Start

```python
from rl_drones.sim import DroneRacingSimEnv

# GPU-batched physics simulation (default)
env = DroneRacingSimEnv(
    num_envs=256,           # Batched on GPU
    device="cuda",
    track="oval",
    domain_rand=False,      # Not yet implemented for GPU
)

# VectorEnv-like interface
obs, info = env.reset()     # obs.shape = (256, 150)

for _ in range(1000):
    actions = np.random.uniform(-1, 1, (256, 4)).astype(np.float32)
    obs, rewards, terminated, truncated, info = env.step(actions)

env.close()
```

## Performance

### PPO Training (mHC Policy)

| Num Envs | PPO Training | 100M Steps | 1B Steps |
|----------|--------------|------------|----------|
| 8192 | ~50k steps/sec | ~33 min | ~5.5 hrs |

RTX 4070 with 8192 envs (default).

### Environment Stepping (Raw)

Pure env.step() throughput without PPO overhead (for reference):

| Num Envs | Throughput |
|----------|------------|
| 8192 | ~670k steps/sec |
| 16384 | ~1.1M steps/sec |
| 32768 | ~1.7M steps/sec |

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
 +- Position -+  +- Velocity -+  +- Quaternion -+  +- Angular Vel -+
     (world)        (world)                          (body frame)
```

### Dynamics Equations

**Position dynamics:**
```
p_dot = v
```

**Velocity dynamics (world frame):**
```
v_dot = R @ f_specific + g

where f_specific = [
    -k_x * v_body_x,                    # X drag
    -k_y * v_body_y,                    # Y drag
    T_total / m - k_z * v_body_z^2      # Thrust - Z drag (quadratic)
]
```

**Orientation dynamics (quaternion):**
```
q_dot = 0.5 * q * [0, omega]
```

**Angular velocity dynamics:**
```
omega_dot = J^-1 @ (tau - omega x (J @ omega) - tau_gyro)

where:
    tau = motor torques from thrust differentials
    tau_gyro = gyroscopic coupling (J_rotor * Omega_rotor x omega)
```

### Motor Response Model

```
omega_motor = (omega_max - omega_min) * sqrt(k*u^2 + (1-k)*u) + omega_min
```

Where:
- `u` is the normalized command [0, 1]
- `k` is the nonlinearity parameter (default 0.5)
- First-order response with time constant tau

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
| J_x, J_y | 0.0023 | kg*m^2 | Roll/pitch inertia |
| J_z | 0.004 | kg*m^2 | Yaw inertia |
| k_drag_xy | 0.1 | - | Lateral drag coefficient |
| k_drag_z | 0.2 | - | Vertical drag coefficient |
| Arm length | 0.1 | m | Motor to CoM distance |
| Motor tau | 0.02 | s | Motor time constant |
| omega_min | 100 | rad/s | Min motor speed |
| omega_max | 2000 | rad/s | Max motor speed |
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
         ^
    TL --+-- TR
       | | |
   <X--+-O-+--X>   O = origin
       | | |
    BL --+-- BR
         v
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

## Track Types

All track generators are implemented in `rl_drones/sim/gates.py` and selectable via the `track` argument in `DroneRacingSimEnv` or `--track` in `scripts/train_rl_sim.py`:

| Track | Gates | Description |
|-------|-------|-------------|
| `circle` | 8 | Circular course with curves and elevation changes (default) |
| `oval` | 4 | High-speed 4-gate oval loop |
| `figure8` | 8 | Figure-8 course with opposing turns and elevation changes |
| `split_s` | 6 | Split-S maneuver track inspired by Swift (with low 1.8m inverted gate) |
| `drl` | 12 | DRL-style evaluation track (~120m with climb, dive, hairpin, and low-pass sections) |
| `straight` | 5 | Straight-line course for testing and debugging |
| `random` | Configurable | Procedurally generated gate layout (`random_track_gates`, default 5 in env / 7 in generator) |

### Predefined Tracks

```python
# Circular track with curves and height changes (8 gates, default)
env = DroneRacingSimEnv(num_envs=256, track="circle")

# 4-gate oval
env = DroneRacingSimEnv(num_envs=256, track="oval")

# Figure-8 track (8 gates)
env = DroneRacingSimEnv(num_envs=256, track="figure8")

# Split-S maneuver track (6 gates)
env = DroneRacingSimEnv(num_envs=256, track="split_s")

# DRL-style evaluation track (12 gates)
env = DroneRacingSimEnv(num_envs=256, track="drl")

# Straight line for testing (5 gates)
env = DroneRacingSimEnv(num_envs=256, track="straight")
```

### Random Track Generation

```python
# Random track with 7 gates
env = DroneRacingSimEnv(num_envs=256, track="random", random_track_gates=7)
```

Random tracks ensure:
- Minimum spacing between gates (5.0m default)
- Height range 1.8-4.0m
- Random yaw orientations

### Multi-Track Curriculum Training

To train sequentially across multiple tracks (default order: `circle`, `figure8`, `split_s`, `oval`, `random`), use `scripts/train_multi_track.py`:

```bash
python scripts/train_multi_track.py
python scripts/train_multi_track.py --tracks circle oval split_s --steps-per-track 100000000
```

---

## Reward Function

The simulator computes rewards using 5 components tuned for fast gate navigation learning:

| Component | Default | Formula | Purpose |
|-----------|---------|---------|---------|
| **Gate Pass** | +50 | Sparse on gate traversal | Primary goal |
| **Progress** | scale=10 | `10 * (φ(t) - φ(t-1))` where `φ=-distance` | Navigate toward gate |
| **Velocity** | scale=0.5 | `0.5 * dot(velocity, gate_direction)` | Reward moving toward gate |
| **Crash** | -50 | Sparse on collision | Penalize crashes |
| **Smoothness** | λ=0.05 | `-0.05 * ||a_t - a_{t-1}||²` | Smooth control |

### Reward Design Rationale

The reward weights are tuned based on Swift (Nature 2023) achieving results in ~100M steps:

- **Progress reward (10x)**: Strong navigation signal - key for learning to fly toward gates
- **Velocity reward (new)**: Rewards velocity component toward gate, not just being closer
- **Reduced crash penalty (-50 vs -100)**: Less dominating, allows more exploration
- **Reduced smoothness (0.05 vs 0.1)**: Allows more aggressive maneuvers

### Sim-to-Real Notes

1. **Velocity**: In sim uses ground truth. In real deployment, velocity comes from pose differencing or IMU integration
2. **Latent features**: In sim uses random noise (128D). Policy will need fine-tuning with real perception latents

### CLI Override

All reward parameters can be overridden via command line:

```bash
python scripts/train_rl_sim.py \
    --gate-reward 50 \
    --crash-penalty -50 \
    --progress-scale 10 \
    --smooth-lambda 0.05 \
    --velocity-scale 0.5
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
# Automatic stage tracking & stage checkpointing via SimCurriculumCallback
# in scripts/train_rl_sim.py (advances when success_rate > 0.8).
# Note: GPU-side velocity/hinge clamping in set_curriculum_stage() is
# currently a no-op stub in SB3VecEnvWrapper.
```

---

## Termination Conditions

Episodes terminate on:

| Condition | Reason |
|-----------|--------|
| `z < ground_height` | Ground collision |
| `z > ceiling_height` | Ceiling collision |
| `||xy|| > arena_radius` | Out of bounds |
| Gate collision | Hit gate frame |
| `||roll|| or ||pitch|| > 0.8*pi` | Flipped over |
| `steps > max_steps` | Time limit (truncation) |

---

## Training

### Basic Training (GPU-accelerated)

```bash
python scripts/train_rl_sim.py
```

### With Options

```bash
# 100M steps (~33 min on RTX 4070)
python scripts/train_rl_sim.py --timesteps 100000000

# Multi-track sequential training (circle -> figure8 -> split_s -> oval -> random)
python scripts/train_multi_track.py

# With visual monitoring of env 0
python scripts/train_rl_sim.py --monitor-env

# With throughput benchmark
python scripts/train_rl_sim.py --benchmark

# Resume from checkpoint
python scripts/train_rl_sim.py --resume checkpoints/sim_rl/ppo_sim.interrupted.zip

# CPU fallback (for debugging)
python scripts/train_rl_sim.py --cpu --n-envs 8
```

### All Options

| Option | Default | Description |
|--------|---------|-------------|
| `--timesteps` | 1B | Total training steps |
| `--n-envs` | 8192 | Parallel environments |
| `--track` | circle | Track type (`circle`, `oval`, `figure8`, `split_s`, `drl`, `straight`, `random`) |
| `--learning-rate` | 3e-4 | PPO learning rate |
| `--n-steps` | 128 | Steps per rollout (128 × 8192 = ~1M samples/update) |
| `--batch-size` | 8192 | Minibatch size |
| `--save-interval` | 100k | Checkpoint frequency (keeps last 10 + best) |
| `--seed` | None | Random seed |
| `--cpu` | False | Use CPU mode instead of GPU |
| `--monitor-env` | False | Enable visualization of env 0 |
| `--benchmark` | False | Run throughput benchmark before training |

### PPO Update Frequency

With defaults (8192 envs, n_steps=128):
- **~1M samples per update** (128 × 8192)
- **~50 updates per minute** at 50k steps/sec
- Policy improves continuously during training

### Checkpointing

- Saves every 100k steps
- **Keeps only last 10** checkpoints (auto-cleanup)
- **Saves best model** separately (`ppo_sim_best.zip`) based on mean episode reward

### BC Warm-Start

The training script automatically loads BC weights if available:

```bash
# BC checkpoint at:
checkpoints/bc_policy.pt
```

---

## Visualization

### Monitor Mode

Use `--monitor-env` to render env 0 while training continues on all envs:

```bash
python scripts/train_rl_sim.py --n-envs 256 --monitor-env
```

This displays a live 3D view of env 0 without significantly impacting training throughput.

### What the Visualization Shows

The renderer is a **simple matplotlib 3D debug view** (not photorealistic):

```
        Z
        ^
        |   [Gate 2]
        |      /
        | ----*----> velocity
        |    /|\
        |   / | \ trajectory
        |  /  |
   [Gate 1]   [Gate 3]
        +----------------> X
```

Elements displayed:
- **Drone**: Cross shape with forward direction indicator (green arrow)
- **Gates**: Rectangles (current target = green, others = orange)
- **Trajectory**: Purple line showing recent path
- **Velocity**: Cyan arrow showing current velocity direction
- **Ground plane**: Gray grid at z=0

---

## File Structure

```
rl_drones/sim/
+-- __init__.py      # Module exports
+-- dynamics.py      # GPU-batched quadrotor physics
+-- gates.py         # GPU-batched gate detection
+-- env.py           # GPU-batched Gymnasium environment + SB3 wrapper
+-- renderer.py      # Matplotlib 3D visualization
+-- README.md        # This file

scripts/
+-- train_rl_sim.py      # PPO training with BC warm-start
+-- train_multi_track.py # Multi-track sequential curriculum training
+-- eval_bc_sim.py       # Evaluate BC policy in sim
+-- eval_rl_sim.py       # Evaluate RL policy in sim

tests/
+-- test_sim.py          # GPU physics, gate, env, and throughput tests
```

---

## Testing

```bash
pytest tests/test_sim.py -v
```

Tests cover:
- Module imports and GPU dynamics (thrust, gravity, quaternion normalization)
- Quaternion utilities (rotation matrix, Euler roundtrip)
- Gate geometry, batched gate pass detection, and track generation
- Environment reset/step, 150D observation format, and SB3 wrapper
- GPU throughput benchmark and observation compatibility with `rewards_v2`

---

## The Perception Gap

### The Problem

This sim trains with "perfect perception" (ground truth state -> 150D). Real deployment uses learned perception which may have errors:

```
SIM:   Ground truth pos -> simulated 150D -> Policy -> Works great
REAL:  Camera -> PerceptionV2 -> noisy 150D -> Policy -> May fail
```

### Mitigations

1. **Observation Noise Injection** (enabled by default):
```python
env = DroneRacingSimEnv(
    obs_noise_pose=0.05,      # Noise std on pose
    obs_noise_velocity=0.1,   # Noise std on velocity
)
```

2. **Domain Randomization**: Makes policy robust to dynamics variations (not yet implemented for GPU)

3. **Test perception separately**: Run `scripts/live_perception.py` on target footage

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
| **Throughput** | ~50k steps/sec (PPO) | ~50 steps/sec |
| **Dependencies** | PyTorch + CUDA | Steam, Proton, X11, uinput |
| **State access** | Ground truth | Screen capture only |
| **Perception** | Simulated | Real (camera -> model) |
| **Physics** | Approximate | Game engine |
| **Best for** | Policy training | Validation |

---

## API Reference

### DroneRacingSimEnv

```python
class DroneRacingSimEnv:
    def __init__(
        self,
        num_envs: int = 256,          # Number of parallel environments
        device: str = "cuda",          # "cuda" or "cpu"
        track: str = "circle",          # Track type
        random_track_gates: int = 5,   # Gates for random tracks
        domain_rand: bool = False,     # Not implemented for GPU
        physics_dt: float = 0.01,      # Physics timestep
        control_dt: float = 0.02,      # Control timestep
        max_steps: int = 2000,         # Episode length limit
        spawn_noise_pos: float = 1.0,  # Spawn position noise
        spawn_noise_yaw: float = 0.3,  # Spawn orientation noise
        spawn_distance: float = 3.46,  # Start distance from gate
        obs_noise_pose: float = 0.05,  # Observation noise
        obs_noise_velocity: float = 0.1,
        camera_fov: float = 150.0,     # Simulated camera FOV
        camera_tilt: float = -30.0,    # Camera tilt angle
        drone_radius: float = 0.15,    # Collision radius
        ground_height: float = 0.3,    # Ground collision threshold
        ceiling_height: float = 10.0,  # Ceiling collision threshold
        arena_radius: float = 50.0,    # Arena boundary
        gate_reward: float = 50.0,     # Sparse gate pass bonus
        crash_penalty: float = -50.0,  # Sparse crash penalty
        progress_scale: float = 10.0,  # Potential-based progress weight
        smooth_lambda: float = 0.05,   # Action smoothness penalty weight
        velocity_scale: float = 0.5,   # Velocity-toward-gate weight
        seed: int = None,              # Random seed
    )

    def reset(self, env_ids: Optional[torch.Tensor] = None) -> tuple[np.ndarray, dict]
    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]
    def enable_monitor_env(self, env_idx: int = 0) -> None
    def render_monitor(self) -> Optional[np.ndarray]
    def close(self) -> None
```

### SB3VecEnvWrapper

Wraps `DroneRacingSimEnv` for Stable Baselines 3 compatibility:

```python
from rl_drones.sim import DroneRacingSimEnv, SB3VecEnvWrapper

env = DroneRacingSimEnv(num_envs=256, device="cuda")
vec_env = SB3VecEnvWrapper(env)

# Now compatible with SB3
from stable_baselines3 import PPO
model = PPO("MlpPolicy", vec_env)
```

### QuadrotorDynamics

```python
class QuadrotorDynamics:
    def __init__(
        self,
        num_envs: int = 256,
        device: str = "cuda",
        params: QuadrotorParams = None,
        dt: float = 0.01,           # Physics timestep
        control_dt: float = 0.02,   # Control timestep
    )

    def reset(self, env_ids=None, position=None, velocity=None, orientation=None, angular_velocity=None)
    def step(self, actions: torch.Tensor)
```

### Gate

```python
class Gate:
    position: np.ndarray       # [3] world position
    yaw: float                 # Orientation
    width: float = 1.5         # Opening width
    height: float = 1.5        # Opening height
    thickness: float = 0.3     # Collision zone depth
    frame_width: float = 0.15  # Frame bar width

    def world_to_gate(self, point: np.ndarray) -> np.ndarray
    def gate_to_world(self, point: np.ndarray) -> np.ndarray
    def get_corners_world(self) -> np.ndarray  # [4, 3]
```

### GateSystem

```python
class GateSystem:
    def __init__(self, gates: list[Gate], num_envs: int = 256, device: str = "cuda")

    def reset(self, env_ids: Optional[torch.Tensor] = None)
    def check_pass_batch(self, current_pos: torch.Tensor, prev_pos: torch.Tensor) -> torch.Tensor
    def check_collision_batch(self, pos: torch.Tensor, drone_radius: float = 0.15) -> torch.Tensor
    def get_relative_pose_batch(self, drone_pos: torch.Tensor, drone_orientation: torch.Tensor) -> torch.Tensor
```

---

## FAQ

### Why build a custom simulator instead of using DCL?

DCL runs at ~50 Hz (screen capture limited), giving ~50 steps/sec. The sim runs at ~50,000 PPO training steps/sec with 8192 envs - a **1000x speedup**. This makes hyperparameter search, architecture experiments, and long training runs practical.

### How does the sim fit with the perception model?

The sim outputs the same 150D observation format as `PerceptionObsBuilderV2`. At deployment, the real perception model replaces the sim's ground-truth observations. The policy architecture remains identical.

### How does BC warm-start work with the sim?

BC is trained on real TII piloted flight data (camera -> perception -> action). The BC weights initialize the RL policy. RL then fine-tunes in the sim. Same `mHCPolicyNetwork` architecture throughout.

### How does the simulator reward relate to RacingRewardV2?

The GPU simulator computes a vectorized inline version of the racing reward (`+50` gate pass, `10x` progress, `0.5x` velocity toward gate, `-50` crash, `-0.05` action smoothness) tuned for fast gate-navigation convergence on GPU without CPU round-trips. All reward weights are configurable via CLI flags in `scripts/train_rl_sim.py`.

### What's the action convention?

**Intuitive**: `+1 = up (max thrust)`, `-1 = down (no thrust)`. This is inverted at the gamepad layer for Xbox compatibility when running in DCL.

### How realistic is the physics?

The physics follows MonoRace equations (quadrotor dynamics, motor response, drag). Observation noise helps bridge sim-to-real. For accurate perception testing, use DCL or real hardware.
