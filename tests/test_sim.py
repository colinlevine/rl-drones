"""Tests for GPU-vectorized drone racing simulator.

Run with: pytest tests/test_sim.py -v
"""

import numpy as np
import pytest
import torch

# Skip all tests if CUDA not available
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available"
)


# =============================================================================
# Test Imports
# =============================================================================


def test_imports():
    """Test that all sim modules can be imported."""
    from rl_drones.sim import (
        QuadrotorDynamics,
        QuadrotorParams,
        Gate,
        GateSystem,
        DroneRacingSimEnv,
        SB3VecEnvWrapper,
    )

    assert QuadrotorDynamics is not None
    assert QuadrotorParams is not None
    assert Gate is not None
    assert GateSystem is not None
    assert DroneRacingSimEnv is not None
    assert SB3VecEnvWrapper is not None


# =============================================================================
# Test Dynamics
# =============================================================================


class TestQuadrotorDynamics:
    """Tests for GPU-batched quadrotor physics simulation."""

    def test_dynamics_init(self):
        """Test dynamics initialization."""
        from rl_drones.sim import QuadrotorDynamics

        dynamics = QuadrotorDynamics(num_envs=4, device="cuda")

        assert dynamics.position.shape == (4, 3)
        assert dynamics.velocity.shape == (4, 3)
        assert dynamics.orientation.shape == (4, 4)
        assert dynamics.angular_velocity.shape == (4, 3)

    def test_dynamics_reset(self):
        """Test dynamics reset."""
        from rl_drones.sim import QuadrotorDynamics

        dynamics = QuadrotorDynamics(num_envs=4, device="cuda")

        # Custom initial position
        init_pos = torch.tensor([[5, 5, 2]] * 4, device="cuda", dtype=torch.float32)
        dynamics.reset(position=init_pos)

        np.testing.assert_array_almost_equal(
            dynamics.position.cpu().numpy(),
            [[5, 5, 2]] * 4
        )

    def test_thrust_increases_altitude(self):
        """Test that positive thrust increases altitude."""
        from rl_drones.sim import QuadrotorDynamics

        dynamics = QuadrotorDynamics(num_envs=1, device="cuda")
        init_pos = torch.tensor([[0, 0, 5]], device="cuda", dtype=torch.float32)
        dynamics.reset(position=init_pos)

        initial_z = dynamics.position[0, 2].item()

        # Full thrust
        full_thrust_action = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda")

        for _ in range(50):
            dynamics.step(full_thrust_action)

        final_z = dynamics.position[0, 2].item()

        assert final_z > initial_z, f"Expected altitude > {initial_z}, got {final_z}"

    def test_zero_thrust_falls(self):
        """Test that zero thrust causes falling."""
        from rl_drones.sim import QuadrotorDynamics

        dynamics = QuadrotorDynamics(num_envs=1, device="cuda")
        init_pos = torch.tensor([[0, 0, 5]], device="cuda", dtype=torch.float32)
        dynamics.reset(position=init_pos)

        initial_z = dynamics.position[0, 2].item()

        # Zero thrust
        zero_thrust_action = torch.tensor([[-1.0, 0.0, 0.0, 0.0]], device="cuda")

        for _ in range(50):
            dynamics.step(zero_thrust_action)

        final_z = dynamics.position[0, 2].item()

        assert final_z < initial_z, f"Expected altitude < {initial_z}, got {final_z}"

    def test_quaternion_normalization(self):
        """Test that orientation quaternion stays normalized."""
        from rl_drones.sim import QuadrotorDynamics

        dynamics = QuadrotorDynamics(num_envs=4, device="cuda")
        dynamics.reset()

        # Random actions
        for _ in range(100):
            action = torch.randn(4, 4, device="cuda") * 0.5
            dynamics.step(action)

            # Quaternions should stay normalized
            norms = torch.linalg.norm(dynamics.orientation, dim=-1)
            np.testing.assert_array_almost_equal(
                norms.cpu().numpy(), [1.0] * 4, decimal=3
            )


class TestQuaternionUtils:
    """Tests for quaternion utility functions."""

    def test_quaternion_to_rotation_matrix(self):
        """Test quaternion to rotation matrix conversion."""
        from rl_drones.sim.dynamics import quaternion_to_rotation_matrix_batch

        # Identity quaternion -> identity rotation
        q_identity = torch.tensor([[1, 0, 0, 0]], device="cuda", dtype=torch.float32)
        R = quaternion_to_rotation_matrix_batch(q_identity)

        np.testing.assert_array_almost_equal(R.cpu().numpy()[0], np.eye(3))

    def test_euler_quaternion_roundtrip(self):
        """Test Euler to quaternion to Euler conversion."""
        from rl_drones.sim.dynamics import (
            euler_to_quaternion_batch,
            quaternion_to_euler_batch,
        )

        euler_original = torch.tensor(
            [[0.1, 0.2, 0.3], [-0.5, 0.0, 1.0], [0.0, 0.0, 0.0]],
            device="cuda", dtype=torch.float32
        )

        q = euler_to_quaternion_batch(euler_original)
        euler_recovered = quaternion_to_euler_batch(q)

        np.testing.assert_array_almost_equal(
            euler_original.cpu().numpy(),
            euler_recovered.cpu().numpy(),
            decimal=5
        )


# =============================================================================
# Test Gates
# =============================================================================


class TestGate:
    """Tests for gate geometry and detection."""

    def test_gate_initialization(self):
        """Test gate initialization."""
        from rl_drones.sim.gates import Gate

        gate = Gate(position=np.array([5, 0, 2]), yaw=np.pi / 4)

        np.testing.assert_array_equal(gate.position, [5, 0, 2])
        assert gate.yaw == np.pi / 4
        assert gate.width == 1.5
        assert gate.height == 1.5

    def test_world_to_gate_transform(self):
        """Test coordinate transformation."""
        from rl_drones.sim.gates import Gate

        gate = Gate(position=np.array([10, 0, 2]), yaw=0)

        # Point at gate center
        point = np.array([10, 0, 2])
        point_gate = gate.world_to_gate(point)
        np.testing.assert_array_almost_equal(point_gate, [0, 0, 0])

        # Point past gate along forward direction (+Y in world -> +Z in gate frame)
        point = np.array([10, 3, 2])
        point_gate = gate.world_to_gate(point)
        np.testing.assert_array_almost_equal(point_gate, [0, 0, 3])
        assert point_gate[2] > 0  # Z positive in gate frame

        # Point above gate center (+Z in world -> +Y in gate frame)
        point_above = np.array([10, 0, 5])
        point_above_gate = gate.world_to_gate(point_above)
        np.testing.assert_array_almost_equal(point_above_gate, [0, 3, 0])

    def test_gate_corners(self):
        """Test gate corner positions."""
        from rl_drones.sim.gates import Gate

        gate = Gate(position=np.array([0, 0, 2]), yaw=0, width=2, height=2)

        corners_world = gate.get_corners_world()
        assert corners_world.shape == (4, 3)

        # Vertical gate at yaw=0: lies in y=0 plane, x in [-1, 1], z in [z - h/2, z + h/2]
        assert np.allclose(corners_world[:, 1], 0)
        assert np.allclose(corners_world[:, 0], [-1, 1, 1, -1])
        assert np.allclose(corners_world[:, 2], [3, 3, 1, 1])


class TestGateSystem:
    """Tests for batched gate system."""

    def test_gate_system_initialization(self):
        """Test gate system initialization."""
        from rl_drones.sim.gates import Gate, GateSystemTorch

        gates = [
            Gate(position=np.array([0, 0, 2])),
            Gate(position=np.array([10, 0, 2])),
            Gate(position=np.array([10, 10, 2])),
        ]
        system = GateSystemTorch(gates, num_envs=4, device="cuda")

        assert system.total_gates == 3
        assert system.current_gate_idx.shape == (4,)

    def test_gate_pass_detection(self):
        """Test batched gate pass detection."""
        from rl_drones.sim.gates import Gate, GateSystemTorch

        gates = [
            Gate(position=np.array([0, 0, 2]), yaw=0),
            Gate(position=np.array([10, 0, 2]), yaw=0),
        ]
        system = GateSystemTorch(gates, num_envs=1, device="cuda")

        # Pass through first gate (yaw=0 has forward along +Y at gate height z=2)
        prev = torch.tensor([[0, -1, 2]], device="cuda", dtype=torch.float32)
        curr = torch.tensor([[0, 1, 2]], device="cuda", dtype=torch.float32)

        passed = system.check_pass_batch(curr, prev)
        assert passed[0].item() == True


class TestTrackGeneration:
    """Tests for track generation functions."""

    def test_oval_track(self):
        """Test oval track generation."""
        from rl_drones.sim.gates import create_oval_track

        gates = create_oval_track(num_gates=4)
        assert len(gates) == 4

    def test_random_track(self):
        """Test random track generation."""
        from rl_drones.sim.gates import create_random_track

        rng = np.random.default_rng(42)
        gates = create_random_track(num_gates=5, rng=rng)
        assert len(gates) == 5

    def test_straight_track(self):
        """Test straight track generation."""
        from rl_drones.sim.gates import create_straight_track

        gates = create_straight_track(num_gates=3)
        assert len(gates) == 3

        # Gates should be in a line
        for i in range(1, len(gates)):
            assert gates[i].position[1] > gates[i - 1].position[1]


# =============================================================================
# Test Environment
# =============================================================================


class TestDroneRacingSimEnv:
    """Tests for the GPU-batched Gymnasium environment."""

    def test_env_initialization(self):
        """Test environment initialization."""
        from rl_drones.sim import DroneRacingSimEnv

        env = DroneRacingSimEnv(num_envs=4, device="cuda", track="straight")

        # Check shapes
        obs, info = env.reset()
        assert obs.shape == (4, 150)

        env.close()

    def test_env_step(self):
        """Test environment step."""
        from rl_drones.sim import DroneRacingSimEnv

        env = DroneRacingSimEnv(num_envs=4, device="cuda", track="straight", seed=42)
        env.reset()

        action = np.array([[0.5, 0.0, 0.0, 0.0]] * 4, dtype=np.float32)
        obs, rewards, terminated, truncated, info = env.step(action)

        assert obs.shape == (4, 150)
        assert rewards.shape == (4,)
        assert terminated.shape == (4,)
        assert truncated.shape == (4,)

        env.close()

    def test_env_observation_format(self):
        """Test that observation matches expected 150D format."""
        from rl_drones.sim import DroneRacingSimEnv

        env = DroneRacingSimEnv(num_envs=1, device="cuda", track="straight", seed=42)
        obs, _ = env.reset()
        obs = obs[0]  # Get first env's observation

        # Check observation indices
        pose = obs[0:6]
        covariance = obs[6:12]
        corner_conf = obs[12:16]
        velocity = obs[16:22]
        latent = obs[22:150]

        assert pose.shape == (6,)
        assert covariance.shape == (6,)
        assert corner_conf.shape == (4,)
        assert velocity.shape == (6,)
        assert latent.shape == (128,)

        env.close()


class TestSB3Wrapper:
    """Tests for SB3 VecEnv wrapper."""

    def test_wrapper_interface(self):
        """Test SB3 wrapper provides correct interface."""
        from rl_drones.sim import DroneRacingSimEnv, SB3VecEnvWrapper

        env = DroneRacingSimEnv(num_envs=4, device="cuda", track="straight")
        vec_env = SB3VecEnvWrapper(env)

        # Check VecEnv attributes
        assert vec_env.num_envs == 4
        assert vec_env.observation_space.shape == (150,)
        assert vec_env.action_space.shape == (4,)

        vec_env.close()


class TestEnvThroughput:
    """Tests for environment throughput."""

    def test_gpu_throughput(self):
        """Test GPU environment throughput."""
        import time
        from rl_drones.sim import DroneRacingSimEnv

        num_envs = 256
        env = DroneRacingSimEnv(num_envs=num_envs, device="cuda", track="oval", seed=42)
        env.reset()

        # Warmup
        actions = np.random.uniform(-1, 1, (num_envs, 4)).astype(np.float32)
        for _ in range(100):
            env.step(actions)

        # Benchmark
        torch.cuda.synchronize()
        n_steps = 1000
        start = time.time()

        for _ in range(n_steps):
            obs, rewards, terminated, truncated, info = env.step(actions)

        torch.cuda.synchronize()
        elapsed = time.time() - start
        throughput = n_steps * num_envs / elapsed

        print(f"\nGPU throughput ({num_envs} envs): {throughput:,.0f} steps/sec")
        assert throughput > 10_000, f"Throughput too low: {throughput:,.0f} steps/sec"

        env.close()


# =============================================================================
# Integration Tests
# =============================================================================


class TestIntegration:
    """Integration tests with existing components."""

    def test_observation_compatibility(self):
        """Test that sim observations match perception format."""
        from rl_drones.sim import DroneRacingSimEnv

        # Import observation indices from both sources
        from rl_drones.rl.rewards_v2 import (
            POSE_START,
            POSE_END,
            COVARIANCE_START,
            COVARIANCE_END,
            CORNER_CONF_START,
            CORNER_CONF_END,
            VELOCITY_START,
            VELOCITY_END,
            LATENT_START,
            LATENT_END,
        )

        env = DroneRacingSimEnv(num_envs=1, device="cuda", track="straight", seed=42)
        obs, _ = env.reset()

        # Check dimensions match expected layout
        assert POSE_END - POSE_START == 6
        assert COVARIANCE_END - COVARIANCE_START == 6
        assert CORNER_CONF_END - CORNER_CONF_START == 4
        assert VELOCITY_END - VELOCITY_START == 6
        assert LATENT_END - LATENT_START == 128
        assert LATENT_END == 150

        env.close()


# =============================================================================
# Main
# =============================================================================


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
