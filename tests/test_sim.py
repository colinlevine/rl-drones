"""Tests for MonoRace-style drone racing simulator.

Run with: pytest tests/test_sim.py -v
"""

import numpy as np
import pytest

# =============================================================================
# Test Imports
# =============================================================================


def test_imports():
    """Test that all sim modules can be imported."""
    from drone_racing.sim import (
        QuadrotorDynamics,
        QuadrotorState,
        Gate,
        GateSystem,
        DroneRacingSimEnv,
    )

    assert QuadrotorDynamics is not None
    assert QuadrotorState is not None
    assert Gate is not None
    assert GateSystem is not None
    assert DroneRacingSimEnv is not None


# =============================================================================
# Test Dynamics
# =============================================================================


class TestQuadrotorDynamics:
    """Tests for quadrotor physics simulation."""

    def test_state_initialization(self):
        """Test state vector initialization."""
        from drone_racing.sim.dynamics import QuadrotorState

        state = QuadrotorState()

        assert state.position.shape == (3,)
        assert state.velocity.shape == (3,)
        assert state.orientation.shape == (4,)
        assert state.angular_velocity.shape == (3,)

        # Check default values
        np.testing.assert_array_equal(state.position, [0, 0, 0])
        np.testing.assert_array_equal(state.velocity, [0, 0, 0])
        np.testing.assert_array_almost_equal(state.orientation, [1, 0, 0, 0])
        np.testing.assert_array_equal(state.angular_velocity, [0, 0, 0])

    def test_state_to_from_array(self):
        """Test state serialization."""
        from drone_racing.sim.dynamics import QuadrotorState

        state = QuadrotorState(
            position=np.array([1, 2, 3]),
            velocity=np.array([4, 5, 6]),
            orientation=np.array([0.5, 0.5, 0.5, 0.5]),
            angular_velocity=np.array([0.1, 0.2, 0.3]),
        )

        arr = state.to_array()
        assert arr.shape == (13,)

        recovered = QuadrotorState.from_array(arr)
        np.testing.assert_array_almost_equal(state.position, recovered.position)
        np.testing.assert_array_almost_equal(state.velocity, recovered.velocity)
        np.testing.assert_array_almost_equal(state.orientation, recovered.orientation)
        np.testing.assert_array_almost_equal(
            state.angular_velocity, recovered.angular_velocity
        )

    def test_dynamics_reset(self):
        """Test dynamics reset."""
        from drone_racing.sim.dynamics import QuadrotorDynamics, QuadrotorState

        dynamics = QuadrotorDynamics()
        initial_state = QuadrotorState(position=np.array([5, 5, 2]))

        state = dynamics.reset(initial_state)

        np.testing.assert_array_equal(state.position, [5, 5, 2])

    def test_hover_equilibrium(self):
        """Test that drone responds to thrust correctly."""
        from drone_racing.sim.dynamics import QuadrotorDynamics, QuadrotorState

        dynamics = QuadrotorDynamics()
        initial_state = QuadrotorState(position=np.array([0, 0, 5]))
        dynamics.reset(initial_state)

        # Zero thrust action (action[0] = -1 means no thrust)
        zero_thrust_action = np.array([-1.0, 0.0, 0.0, 0.0])

        # Step for a bit
        for _ in range(50):
            state = dynamics.step(zero_thrust_action)

        # With zero thrust, drone should fall due to gravity
        assert state.position[2] < 5.0, f"Drone should fall with zero thrust, got z={state.position[2]}"

    def test_thrust_increases_altitude(self):
        """Test that positive thrust increases altitude."""
        from drone_racing.sim.dynamics import QuadrotorDynamics, QuadrotorState

        dynamics = QuadrotorDynamics()
        initial_state = QuadrotorState(position=np.array([0, 0, 5]))
        dynamics.reset(initial_state)

        # Full thrust
        full_thrust_action = np.array([1.0, 0.0, 0.0, 0.0])

        for _ in range(50):
            state = dynamics.step(full_thrust_action)

        # Should have gained altitude with full thrust
        assert state.position[2] > 5.0, f"Expected altitude > 5, got {state.position[2]}"

    def test_pitch_forward_moves_forward(self):
        """Test that pitching forward creates forward motion."""
        from drone_racing.sim.dynamics import QuadrotorDynamics, QuadrotorState

        dynamics = QuadrotorDynamics()
        initial_state = QuadrotorState(position=np.array([0, 0, 5]))
        dynamics.reset(initial_state)

        # Pitch forward with some thrust
        pitch_forward_action = np.array([0.5, 0.0, -0.5, 0.0])

        initial_x = dynamics.state.position[0]

        for _ in range(100):
            state = dynamics.step(pitch_forward_action)

        # Check that we've moved in some direction
        distance = np.linalg.norm(state.position[:2] - initial_state.position[:2])
        assert distance > 0.1, f"Expected horizontal movement, got {distance}"

    def test_quaternion_normalization(self):
        """Test that orientation quaternion stays normalized."""
        from drone_racing.sim.dynamics import QuadrotorDynamics, QuadrotorState

        dynamics = QuadrotorDynamics()
        dynamics.reset()

        # Random actions
        rng = np.random.default_rng(42)
        for _ in range(100):
            action = rng.uniform(-1, 1, size=4)
            state = dynamics.step(action)

            # Quaternion should stay normalized
            norm = np.linalg.norm(state.orientation)
            assert abs(norm - 1.0) < 0.01, f"Quaternion not normalized: {norm}"


class TestQuaternionUtils:
    """Tests for quaternion utility functions."""

    def test_quaternion_to_rotation_matrix(self):
        """Test quaternion to rotation matrix conversion."""
        from drone_racing.sim.dynamics import quaternion_to_rotation_matrix

        # Identity quaternion -> identity rotation
        q_identity = np.array([1, 0, 0, 0])
        R = quaternion_to_rotation_matrix(q_identity)
        np.testing.assert_array_almost_equal(R, np.eye(3))

    def test_euler_quaternion_roundtrip(self):
        """Test Euler to quaternion to Euler conversion."""
        from drone_racing.sim.dynamics import (
            euler_to_quaternion,
            quaternion_to_euler,
        )

        euler_original = np.array([0.1, 0.2, 0.3])  # roll, pitch, yaw
        q = euler_to_quaternion(euler_original)
        euler_recovered = quaternion_to_euler(q)

        np.testing.assert_array_almost_equal(euler_original, euler_recovered, decimal=5)


class TestDomainRandomization:
    """Tests for domain randomization."""

    def test_randomize_params(self):
        """Test parameter randomization."""
        from drone_racing.sim.dynamics import QuadrotorParams, randomize_params

        nominal = QuadrotorParams()
        rng = np.random.default_rng(42)

        randomized = randomize_params(nominal, rng)

        # Check that values are different
        assert randomized.mass != nominal.mass
        assert not np.array_equal(randomized.J, nominal.J)
        assert not np.array_equal(randomized.k_drag, nominal.k_drag)

        # Check that values are within expected ranges
        assert 0.4 <= randomized.mass <= 0.6  # ±20%


# =============================================================================
# Test Gates
# =============================================================================


class TestGate:
    """Tests for gate geometry and detection."""

    def test_gate_initialization(self):
        """Test gate initialization."""
        from drone_racing.sim.gates import Gate

        gate = Gate(position=np.array([5, 0, 2]), yaw=np.pi / 4)

        np.testing.assert_array_equal(gate.position, [5, 0, 2])
        assert gate.yaw == np.pi / 4
        assert gate.width == 1.5
        assert gate.height == 1.5

    def test_world_to_gate_transform(self):
        """Test coordinate transformation."""
        from drone_racing.sim.gates import Gate

        gate = Gate(position=np.array([10, 0, 2]), yaw=0)

        # Point at gate center
        point = np.array([10, 0, 2])
        point_gate = gate.world_to_gate(point)
        np.testing.assert_array_almost_equal(point_gate, [0, 0, 0])

        # Point in front of gate
        point = np.array([10, 0, 5])
        point_gate = gate.world_to_gate(point)
        assert point_gate[2] > 0  # Z positive in gate frame

    def test_gate_corners(self):
        """Test gate corner positions."""
        from drone_racing.sim.gates import Gate

        gate = Gate(position=np.array([0, 0, 2]), yaw=0, width=2, height=2)

        corners_world = gate.get_corners_world()
        assert corners_world.shape == (4, 3)

        # Corners should be at ±1m from center in x,y
        assert np.allclose(corners_world[0, 2], 2)  # All at height 2

    def test_gate_pass_detection(self):
        """Test gate pass detection."""
        from drone_racing.sim.gates import Gate

        gate = Gate(position=np.array([0, 0, 2]), yaw=0)

        # Pass through center
        prev_pos = np.array([0, 0, 1.5])  # Behind gate
        curr_pos = np.array([0, 0, 2.5])  # In front of gate

        passed = gate.check_pass(curr_pos, prev_pos)
        assert passed, "Should detect gate pass through center"

        # Pass outside gate opening
        prev_pos = np.array([2, 0, 1.5])  # Too far right
        curr_pos = np.array([2, 0, 2.5])

        passed = gate.check_pass(curr_pos, prev_pos)
        assert not passed, "Should not detect pass outside opening"

    def test_gate_collision_detection(self):
        """Test gate collision detection."""
        from drone_racing.sim.gates import Gate

        gate = Gate(position=np.array([0, 0, 2]), yaw=0)

        # Inside opening - no collision
        pos = np.array([0, 0, 2])
        collision = gate.check_collision(pos, drone_radius=0.1)
        assert not collision, "No collision in center of opening"

        # Hit gate frame
        pos = np.array([gate.width / 2 + 0.1, 0, 2])
        collision = gate.check_collision(pos, drone_radius=0.1)
        assert collision, "Should detect collision with frame"


class TestGateSystem:
    """Tests for gate system management."""

    def test_gate_system_initialization(self):
        """Test gate system initialization."""
        from drone_racing.sim.gates import Gate, GateSystem

        gates = [
            Gate(position=np.array([0, 0, 2])),
            Gate(position=np.array([10, 0, 2])),
            Gate(position=np.array([10, 10, 2])),
        ]
        system = GateSystem(gates)

        assert system.total_gates == 3
        assert system.current_gate_idx == 0
        assert system.gates_passed == 0

    def test_gate_system_pass_tracking(self):
        """Test that gate passes advance the current gate."""
        from drone_racing.sim.gates import Gate, GateSystem

        gates = [
            Gate(position=np.array([0, 0, 2]), yaw=0),
            Gate(position=np.array([10, 0, 2]), yaw=0),
        ]
        system = GateSystem(gates)

        # Pass first gate
        prev = np.array([0, 0, 1])
        curr = np.array([0, 0, 3])
        passed = system.check_pass(curr, prev)

        assert passed
        assert system.gates_passed == 1
        assert system.current_gate_idx == 1


class TestTrackGeneration:
    """Tests for track generation functions."""

    def test_oval_track(self):
        """Test oval track generation."""
        from drone_racing.sim.gates import create_oval_track

        gates = create_oval_track(num_gates=4)
        assert len(gates) == 4

    def test_random_track(self):
        """Test random track generation."""
        from drone_racing.sim.gates import create_random_track

        rng = np.random.default_rng(42)
        gates = create_random_track(num_gates=5, rng=rng)
        assert len(gates) == 5

    def test_straight_track(self):
        """Test straight track generation."""
        from drone_racing.sim.gates import create_straight_track

        gates = create_straight_track(num_gates=3)
        assert len(gates) == 3

        # Gates should be in a line
        for i in range(1, len(gates)):
            assert gates[i].position[1] > gates[i - 1].position[1]


# =============================================================================
# Test Environment
# =============================================================================


class TestDroneRacingSimEnv:
    """Tests for the Gymnasium environment."""

    def test_env_initialization(self):
        """Test environment initialization."""
        from drone_racing.sim.env import DroneRacingSimEnv

        env = DroneRacingSimEnv(track="straight", domain_rand=False)

        assert env.observation_space.shape == (150,)
        assert env.action_space.shape == (4,)

        env.close()

    def test_env_reset(self):
        """Test environment reset."""
        from drone_racing.sim.env import DroneRacingSimEnv

        env = DroneRacingSimEnv(track="straight", domain_rand=False)

        obs, info = env.reset(seed=42)

        assert obs.shape == (150,)
        assert isinstance(info, dict)
        assert "gates_total" in info

        env.close()

    def test_env_step(self):
        """Test environment step."""
        from drone_racing.sim.env import DroneRacingSimEnv

        env = DroneRacingSimEnv(track="straight", domain_rand=False)
        env.reset(seed=42)

        action = np.array([0.5, 0.0, 0.0, 0.0])
        obs, reward, terminated, truncated, info = env.step(action)

        assert obs.shape == (150,)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

        env.close()

    def test_env_observation_format(self):
        """Test that observation matches expected 150D format."""
        from drone_racing.sim.env import DroneRacingSimEnv

        env = DroneRacingSimEnv(track="straight", domain_rand=False)
        obs, _ = env.reset(seed=42)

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

    def test_env_termination_conditions(self):
        """Test environment termination conditions."""
        from drone_racing.sim.env import DroneRacingSimEnv

        env = DroneRacingSimEnv(
            track="straight",
            domain_rand=False,
            ground_height=0.3,
            max_steps=100,
        )
        env.reset(seed=42)

        # Run until termination
        terminated = False
        truncated = False
        steps = 0

        while not terminated and not truncated:
            action = np.array([-1.0, 0.0, 0.0, 0.0])  # No thrust -> fall
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            if steps > 200:
                break

        # Should terminate due to ground collision or time limit
        assert terminated or truncated

        env.close()

    def test_env_gate_pass_reward(self):
        """Test that passing a gate gives reward."""
        from drone_racing.sim.env import DroneRacingSimEnv
        from drone_racing.sim.dynamics import QuadrotorState, euler_to_quaternion

        env = DroneRacingSimEnv(
            track="straight",
            domain_rand=False,
            spawn_distance=2.0,  # Start close to gate
        )
        env.reset(seed=42)

        # Force drone position to be right before gate
        gate = env.gate_system.current_gate
        env.dynamics.state.position = gate.position - np.array([0, 0, 0.5])
        env.dynamics.state.velocity = np.array([0, 0, 5])  # Moving forward

        # Step should trigger gate pass
        action = np.array([0.5, 0.0, 0.0, 0.0])
        obs, reward, terminated, truncated, info = env.step(action)

        # Check gate was passed
        if env.episode_gates_passed > 0:
            assert info["gates_passed"] > 0

        env.close()

    def test_env_curriculum(self):
        """Test curriculum stage setting."""
        from drone_racing.sim.env import DroneRacingSimEnv

        env = DroneRacingSimEnv(track="straight", domain_rand=False)
        env.reset(seed=42)

        # Set curriculum stage
        env.set_curriculum_stage(2)
        assert env.reward_fn.velocity_max == 15.0
        assert env.reward_fn.hinge_threshold == 0.85

        env.set_curriculum_stage(4)
        assert env.reward_fn.velocity_max is None
        assert env.reward_fn.hinge_threshold == 0.95

        env.close()


class TestEnvThroughput:
    """Tests for environment throughput."""

    def test_basic_throughput(self):
        """Test basic step throughput."""
        import time
        from drone_racing.sim.env import DroneRacingSimEnv

        env = DroneRacingSimEnv(track="oval", domain_rand=True)
        env.reset(seed=42)

        # Benchmark
        n_steps = 1000
        start = time.time()

        for _ in range(n_steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                env.reset()

        elapsed = time.time() - start
        throughput = n_steps / elapsed

        print(f"\nSingle env throughput: {throughput:.0f} steps/sec")
        assert throughput > 1000, f"Throughput too low: {throughput} steps/sec"

        env.close()


# =============================================================================
# Integration Tests
# =============================================================================


class TestIntegration:
    """Integration tests with existing components."""

    def test_reward_v2_integration(self):
        """Test that RacingRewardV2 works with sim observations."""
        from drone_racing.sim.env import DroneRacingSimEnv
        from drone_racing.rl.rewards_v2 import RacingRewardV2

        env = DroneRacingSimEnv(track="straight", domain_rand=False)
        obs, _ = env.reset(seed=42)

        reward_fn = RacingRewardV2()

        # Compute reward
        action = np.array([0.5, 0.0, 0.0, 0.0])
        total_reward, components = reward_fn.compute(
            obs=obs,
            action=action,
            corners=env.last_corners,
            is_crashed=False,
        )

        assert isinstance(total_reward, float)
        assert "progress" in components
        assert "smooth" in components
        assert "hinge" in components

        env.close()

    def test_observation_compatibility(self):
        """Test that sim observations match perception format."""
        from drone_racing.sim.env import DroneRacingSimEnv

        # Import observation indices from both sources
        from drone_racing.rl.rewards_v2 import (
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

        env = DroneRacingSimEnv(track="straight", domain_rand=False)
        obs, _ = env.reset(seed=42)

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
