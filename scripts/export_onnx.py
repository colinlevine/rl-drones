#!/usr/bin/env python3
"""Export trained model to ONNX format for TensorRT optimization.

Usage:
    python scripts/export_onnx.py --checkpoint checkpoints/best_model.pt
    python scripts/export_onnx.py --checkpoint checkpoints/best_model.pt --output model.onnx
"""

import argparse
from pathlib import Path
import time

import torch
import torch.onnx

from drone_racing.models.backbone import PerceptionBackbone, PerceptionModel


def export_backbone(
    checkpoint_path: str,
    output_path: str,
    arch: str = "resnet18",
    image_size: int = 224,
    opset_version: int = 17,
    simplify: bool = True,
) -> None:
    """Export backbone to ONNX.

    Args:
        checkpoint_path: Path to trained checkpoint
        output_path: Output ONNX file path
        arch: Backbone architecture
        image_size: Input image size
        opset_version: ONNX opset version
        simplify: Whether to simplify the ONNX model
    """
    print(f"Loading checkpoint from {checkpoint_path}")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Create model
    model = PerceptionBackbone(arch=arch, pretrained=False)

    # Load weights
    if "backbone_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["backbone_state_dict"])
    elif "model_state_dict" in checkpoint:
        # Extract backbone weights from full model
        state_dict = {
            k.replace("backbone.", ""): v
            for k, v in checkpoint["model_state_dict"].items()
            if k.startswith("backbone.")
        }
        model.load_state_dict(state_dict)
    else:
        print("Warning: Could not find backbone weights, using random initialization")

    model.eval()

    # Create dummy input
    dummy_input = torch.randn(1, 3, image_size, image_size)

    # Export to ONNX
    print(f"Exporting to {output_path}")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["features"],
        dynamic_axes={
            "image": {0: "batch_size"},
            "features": {0: "batch_size"},
        },
    )

    print(f"Exported ONNX model to {output_path}")

    # Verify the exported model
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model validation passed!")

        # Print model info
        print(f"  Input shape: [batch, 3, {image_size}, {image_size}]")
        print(f"  Output shape: [batch, {model.feature_dim}]")

    except ImportError:
        print("Note: Install 'onnx' package to verify exported model")

    # Simplify if requested
    if simplify:
        try:
            import onnxsim
            print("Simplifying ONNX model...")
            model_simp, check = onnxsim.simplify(output_path)
            if check:
                onnx.save(model_simp, output_path)
                print("Model simplified successfully!")
            else:
                print("Warning: Simplified model validation failed, keeping original")
        except ImportError:
            print("Note: Install 'onnxsim' package to simplify model")


def benchmark_onnx(
    onnx_path: str,
    image_size: int = 224,
    num_iterations: int = 100,
    warmup: int = 10,
) -> None:
    """Benchmark ONNX model inference.

    Args:
        onnx_path: Path to ONNX model
        image_size: Input image size
        num_iterations: Number of benchmark iterations
        warmup: Number of warmup iterations
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print("Install 'onnxruntime' or 'onnxruntime-gpu' to benchmark")
        return

    print(f"\nBenchmarking {onnx_path}")

    # Check available providers
    providers = ort.get_available_providers()
    print(f"Available providers: {providers}")

    # Prefer CUDA if available
    if "CUDAExecutionProvider" in providers:
        session = ort.InferenceSession(
            onnx_path,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        print("Using CUDA execution provider")
    else:
        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        print("Using CPU execution provider")

    # Create dummy input
    import numpy as np
    dummy_input = np.random.randn(1, 3, image_size, image_size).astype(np.float32)

    # Warmup
    print(f"Warming up ({warmup} iterations)...")
    for _ in range(warmup):
        session.run(None, {"image": dummy_input})

    # Benchmark
    print(f"Benchmarking ({num_iterations} iterations)...")
    times = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        session.run(None, {"image": dummy_input})
        end = time.perf_counter()
        times.append((end - start) * 1000)  # Convert to ms

    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)

    print(f"\nResults:")
    print(f"  Average latency: {avg_time:.2f} ms")
    print(f"  Min latency: {min_time:.2f} ms")
    print(f"  Max latency: {max_time:.2f} ms")
    print(f"  Throughput: {1000 / avg_time:.1f} FPS")

    # Check if we meet the target
    target_ms = 5.0
    if avg_time <= target_ms:
        print(f"  ✓ Meets target (<{target_ms}ms)")
    else:
        print(f"  ✗ Does not meet target (<{target_ms}ms)")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Export trained backbone to ONNX format"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained checkpoint",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output ONNX file path (default: checkpoint_dir/backbone.onnx)",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=["resnet18", "mobilenetv3_large"],
        default="resnet18",
        help="Backbone architecture",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Input image size",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version",
    )
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="Disable ONNX simplification",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run inference benchmark after export",
    )
    parser.add_argument(
        "--benchmark-iterations",
        type=int,
        default=100,
        help="Number of benchmark iterations",
    )

    args = parser.parse_args()

    # Determine output path
    if args.output is None:
        checkpoint_dir = Path(args.checkpoint).parent
        args.output = str(checkpoint_dir / "backbone.onnx")

    # Export
    export_backbone(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        arch=args.arch,
        image_size=args.image_size,
        opset_version=args.opset,
        simplify=not args.no_simplify,
    )

    # Benchmark if requested
    if args.benchmark:
        benchmark_onnx(
            onnx_path=args.output,
            image_size=args.image_size,
            num_iterations=args.benchmark_iterations,
        )


if __name__ == "__main__":
    main()
