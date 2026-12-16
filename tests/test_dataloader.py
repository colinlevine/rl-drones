"""Unit tests for data loading modules."""

import tempfile
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch
from PIL import Image

from rl_drones.data.base import DroneDataset, DroneSample, collate_drone_samples
from rl_drones.data.sync import (
    compute_delta_pose,
    find_nearest_timestamp,
    interpolate_poses,
    quaternion_to_euler,
    euler_to_quaternion,
)
from rl_drones.data.transforms import (
    get_train_transforms,
    get_val_transforms,
    denormalize,
)
from rl_drones.models.backbone import PerceptionBackbone, PerceptionModel


class TestSyncUtilities:
    """Test synchronization utilities."""

    def test_find_nearest_timestamp(self):
        """Test finding nearest timestamp."""
        reference = np.array([100, 200, 300, 400, 500])

        # Exact match
        assert find_nearest_timestamp(200, reference, tolerance_ns=10) == 1

        # Within tolerance
        assert find_nearest_timestamp(205, reference, tolerance_ns=10) == 1

        # Outside tolerance
        assert find_nearest_timestamp(250, reference, tolerance_ns=10) is None

    def test_interpolate_poses(self):
        """Test pose interpolation."""
        # Simple linear trajectory
        pose_ts = np.array([0, 1e9, 2e9])  # 0, 1, 2 seconds in ns
        positions = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [2, 0, 0],
        ], dtype=np.float32)
        quaternions = np.array([
            [1, 0, 0, 0],  # identity
            [1, 0, 0, 0],
            [1, 0, 0, 0],
        ], dtype=np.float32)

        query_ts = np.array([0.5e9])  # 0.5 seconds

        interp_pos, interp_quat = interpolate_poses(
            query_ts, pose_ts, positions, quaternions
        )

        # Should be halfway between first two poses
        assert np.allclose(interp_pos[0], [0.5, 0, 0], atol=1e-5)
        assert np.allclose(interp_quat[0], [1, 0, 0, 0], atol=1e-5)

    def test_compute_delta_pose(self):
        """Test delta pose computation."""
        # No motion
        pos1 = np.array([0, 0, 0])
        quat1 = np.array([1, 0, 0, 0])  # wxyz
        pos2 = np.array([0, 0, 0])
        quat2 = np.array([1, 0, 0, 0])

        delta = compute_delta_pose(pos1, quat1, pos2, quat2)
        assert delta.shape == (6,)
        assert np.allclose(delta, 0, atol=1e-5)

        # Forward translation
        pos2 = np.array([1, 0, 0])
        delta = compute_delta_pose(pos1, quat1, pos2, quat2)
        assert np.allclose(delta[:3], [1, 0, 0], atol=1e-5)

    def test_quaternion_euler_conversion(self):
        """Test quaternion <-> euler conversion."""
        # Identity rotation
        quat = np.array([1, 0, 0, 0])
        euler = quaternion_to_euler(quat)
        assert np.allclose(euler, 0, atol=1e-5)

        # Round trip
        quat_recovered = euler_to_quaternion(euler)
        assert np.allclose(np.abs(quat_recovered), np.abs(quat), atol=1e-5)


class TestTransforms:
    """Test image transforms."""

    def test_train_transforms(self):
        """Test training transforms."""
        transform = get_train_transforms(image_size=224)

        # Create dummy image
        img = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))

        # Apply transform
        tensor = transform(img)

        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == torch.float32

    def test_val_transforms(self):
        """Test validation transforms."""
        transform = get_val_transforms(image_size=224)

        img = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
        tensor = transform(img)

        assert tensor.shape == (3, 224, 224)

    def test_denormalize(self):
        """Test denormalization."""
        # Normalized tensor
        tensor = torch.randn(3, 224, 224)

        denorm = denormalize(tensor)

        # Should be roughly in [0, 1] range (with some values possibly outside)
        assert denorm.shape == tensor.shape

        # Batch version
        batch_tensor = torch.randn(4, 3, 224, 224)
        batch_denorm = denormalize(batch_tensor)
        assert batch_denorm.shape == batch_tensor.shape


class TestBackbone:
    """Test backbone models."""

    def test_resnet18_backbone(self):
        """Test ResNet-18 backbone."""
        backbone = PerceptionBackbone(arch="resnet18", pretrained=False)

        # Forward pass
        x = torch.randn(2, 3, 224, 224)
        features = backbone(x)

        assert features.shape == (2, 512)

    def test_mobilenetv3_backbone(self):
        """Test MobileNetV3 backbone."""
        backbone = PerceptionBackbone(arch="mobilenetv3_large", pretrained=False)

        x = torch.randn(2, 3, 224, 224)
        features = backbone(x)

        assert features.shape == (2, 1280)

    def test_perception_model(self):
        """Test full perception model."""
        model = PerceptionModel(arch="resnet18", pretrained=False)

        x = torch.randn(2, 3, 224, 224)
        output = model(x)

        assert isinstance(output, dict)
        assert output["delta_pose"].shape == (2, 6)


class TestEProPnP:
    """Test EPro-PnP differentiable pose estimation."""

    def test_frontal_gate_y_down_reprojection_and_depth(self):
        """Frontal gate in Y-down normalized coords has <1e-3 reproj error and accurate depth."""
        from rl_drones.models.epro_pnp import EProPnP, GATE_WIDTH

        image_size = 384
        focal_length = 500.0
        target_depth = 5.0
        pnp = EProPnP(num_iterations=3, image_size=image_size, focal_length=focal_length)

        # Half-size in normalized [0, 1] coords for a centered frontal 1.5m gate at z=5.0m
        h = (focal_length * (GATE_WIDTH / 2.0) / target_depth) / image_size
        corners = torch.tensor(
            [[
                [0.5 - h, 0.5 - h],  # top-left
                [0.5 + h, 0.5 - h],  # top-right
                [0.5 + h, 0.5 + h],  # bottom-right
                [0.5 - h, 0.5 + h],  # bottom-left
            ]],
            dtype=torch.float32,
        )
        conf = torch.ones(1, 4)

        pose, covariance = pnp(corners, conf)
        reproj_err = pnp.compute_reprojection_error(corners, pose)

        assert pose.shape == (1, 6)
        assert covariance.shape == (1, 6)
        assert reproj_err.max().item() < 1e-3, f"Reprojection error too high: {reproj_err}"
        assert torch.isclose(pose[0, 2], torch.tensor(target_depth), atol=1e-3)

    def test_pose_reprojection_loss_symmetric_corner_gradients(self):
        """Gradients wrt all 4 corners have equal norms for a centered frontal square gate."""
        import torch.nn.functional as F
        from rl_drones.models.epro_pnp import EProPnP

        pnp = EProPnP(num_iterations=3, image_size=384, focal_length=500.0)

        # Ground-truth frontal square gate (dyadic normalized half-size)
        h_gt = 0.125
        gt_corners = torch.tensor(
            [[
                [0.5 - h_gt, 0.5 - h_gt],
                [0.5 + h_gt, 0.5 - h_gt],
                [0.5 + h_gt, 0.5 + h_gt],
                [0.5 - h_gt, 0.5 + h_gt],
            ]],
            dtype=torch.float32,
        )

        # Predicted centered frontal square gate at a different scale
        h_pred = 0.25
        pred_corners = torch.tensor(
            [[
                [0.5 - h_pred, 0.5 - h_pred],
                [0.5 + h_pred, 0.5 - h_pred],
                [0.5 + h_pred, 0.5 + h_pred],
                [0.5 - h_pred, 0.5 + h_pred],
            ]],
            dtype=torch.float32,
            requires_grad=True,
        )
        conf = torch.ones(1, 4)
        visibility = torch.ones(1, 4)

        pred_pose, _ = pnp(pred_corners, conf)
        reproj_error = pnp.compute_reprojection_error(gt_corners, pred_pose).clamp(max=2.0)
        weighted_error = reproj_error * visibility
        loss = F.smooth_l1_loss(
            weighted_error,
            torch.zeros_like(weighted_error),
            reduction="sum",
        ) / (visibility.sum() + 1e-6)
        loss.backward()

        assert pred_corners.grad is not None
        grad_norms = pred_corners.grad.norm(dim=-1)[0]  # [4]
        assert torch.all(grad_norms > 0), f"Expected non-zero corner gradients, got {grad_norms}"
        assert torch.allclose(grad_norms, grad_norms[0].expand_as(grad_norms), atol=1e-6), (
            f"Asymmetric corner gradient norms: {grad_norms}"
        )

    def test_batch_independence(self):
        """Batch size > 1 produces identical per-sample poses regardless of other batch items."""
        from rl_drones.models.epro_pnp import EProPnP

        pnp = EProPnP(num_iterations=3, image_size=384, focal_length=500.0)
        pnp.eval()

        # Two distinct non-square gates with opposite spread-error signs
        corners_a = torch.tensor(
            [[[0.20, 0.25], [0.80, 0.22], [0.75, 0.78], [0.22, 0.75]]],
            dtype=torch.float32,
        )
        corners_b = torch.tensor(
            [[[0.20, 0.30], [0.80, 0.30], [0.80, 0.70], [0.20, 0.70]]],
            dtype=torch.float32,
        )
        conf_a = torch.tensor([[0.9, 0.8, 0.95, 0.85]])
        conf_b = torch.tensor([[0.7, 0.9, 0.6, 0.8]])

        with torch.no_grad():
            pose_a_solo, _ = pnp(corners_a, conf_a)
            pose_b_solo, _ = pnp(corners_b, conf_b)
            pose_batch, _ = pnp(
                torch.cat([corners_a, corners_b], dim=0),
                torch.cat([conf_a, conf_b], dim=0),
            )

        assert torch.allclose(pose_batch[0], pose_a_solo[0], atol=1e-5)
        assert torch.allclose(pose_batch[1], pose_b_solo[0], atol=1e-5)


class TestDroneSample:
    """Test DroneSample dataclass."""

    def test_sample_creation(self):
        """Test creating a DroneSample."""
        sample = DroneSample(
            image=torch.randn(3, 224, 224),
            delta_pose=torch.randn(6),
            timestamp=1234567890,
        )

        assert sample.image.shape == (3, 224, 224)
        assert sample.delta_pose.shape == (6,)
        assert sample.timestamp == 1234567890
        assert sample.next_image is None
        assert sample.pose is None
        assert sample.imu is None

    def test_collate_samples(self):
        """Test collating samples into batch."""
        samples = [
            DroneSample(
                image=torch.randn(3, 224, 224),
                delta_pose=torch.randn(6),
                timestamp=i * 1000,
            )
            for i in range(4)
        ]

        batch = collate_drone_samples(samples)

        assert batch["image"].shape == (4, 3, 224, 224)
        assert batch["delta_pose"].shape == (4, 6)
        assert batch["timestamp"].shape == (4,)


class TestMockDataset:
    """Test with mock dataset."""

    @pytest.fixture
    def mock_euroc_sequence(self, tmp_path):
        """Create a mock EuRoC sequence structure."""
        seq_path = tmp_path / "MH_01_easy" / "mav0"

        # Create directories
        cam_data = seq_path / "cam0" / "data"
        cam_data.mkdir(parents=True)

        gt_dir = seq_path / "state_groundtruth_estimate0"
        gt_dir.mkdir(parents=True)

        # Create mock images
        timestamps = [1000000000 + i * 50000000 for i in range(10)]  # 50ms apart
        for ts in timestamps:
            img = Image.fromarray(np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8))
            img.save(cam_data / f"{ts}.png")

        # Create camera CSV
        with open(seq_path / "cam0" / "data.csv", "w") as f:
            f.write("#timestamp [ns],filename\n")
            for ts in timestamps:
                f.write(f"{ts},{ts}.png\n")

        # Create ground truth CSV
        with open(gt_dir / "data.csv", "w") as f:
            f.write("#timestamp,p_x,p_y,p_z,q_w,q_x,q_y,q_z,v_x,v_y,v_z,b_w_x,b_w_y,b_w_z,b_a_x,b_a_y,b_a_z\n")
            for i, ts in enumerate(timestamps):
                # Simple forward motion
                f.write(f"{ts},{i*0.1},0,0,1,0,0,0,0,0,0,0,0,0,0,0,0\n")

        return tmp_path

    def test_mock_euroc_loading(self, mock_euroc_sequence):
        """Test loading mock EuRoC dataset."""
        from rl_drones.data.euroc import EuRoCDataset

        dataset = EuRoCDataset(
            root=mock_euroc_sequence,
            sequences=["MH_01_easy"],
            transform=get_train_transforms(224),
        )

        assert len(dataset) > 0

        # Get a sample
        sample = dataset[0]
        assert isinstance(sample, DroneSample)
        assert sample.image.shape == (3, 224, 224)
        assert sample.delta_pose.shape == (6,)


class TestInferenceBenchmark:
    """Test inference performance."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_backbone_latency(self):
        """Benchmark backbone inference latency."""
        backbone = PerceptionBackbone(arch="resnet18", pretrained=False).cuda()
        backbone.eval()

        x = torch.randn(1, 3, 224, 224).cuda()

        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = backbone(x)

        # Benchmark
        torch.cuda.synchronize()
        import time
        start = time.perf_counter()

        with torch.no_grad():
            for _ in range(100):
                _ = backbone(x)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        avg_ms = (elapsed / 100) * 1000
        print(f"\nResNet-18 backbone latency: {avg_ms:.2f} ms")

        # Target is <5ms for backbone alone
        assert avg_ms < 10, f"Backbone too slow: {avg_ms:.2f}ms (target <5ms)"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
