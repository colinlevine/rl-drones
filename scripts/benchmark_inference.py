#!/usr/bin/env python3
"""Benchmark inference latency for perception models.

Measures GPU inference time using CUDA events for accurate timing.

Targets:
    V1 (ResNet-18, 224x224):     <5ms mean, <10ms p99
    V2 (ConvNeXt-Nano, 384x384): <2ms mean, <3ms p99

Usage:
    # V1 benchmarks
    python scripts/benchmark_inference.py --version v1
    python scripts/benchmark_inference.py --version v1 --backbone mobilenetv3_large

    # V2 benchmarks
    python scripts/benchmark_inference.py --version v2
    python scripts/benchmark_inference.py --version v2 --use-compile

    # Compare all
    python scripts/benchmark_inference.py --compare-all
"""

import argparse
from typing import Optional

import numpy as np
import torch


def benchmark_model(
    model: torch.nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
    warmup_iterations: int = 50,
    benchmark_iterations: int = 200,
    device: str = "cuda",
) -> dict:
    """Benchmark model inference latency using CUDA events.

    Args:
        model: PyTorch model to benchmark
        input_size: Input tensor size (batch, channels, height, width)
        warmup_iterations: Number of warmup iterations
        benchmark_iterations: Number of timed iterations
        device: Device to run on

    Returns:
        Dictionary with latency statistics (in milliseconds)
    """
    model = model.to(device)
    model.eval()

    # Create dummy input
    dummy_input = torch.randn(input_size, device=device)

    # Warmup
    print(f"Warming up ({warmup_iterations} iterations)...")
    with torch.no_grad():
        for _ in range(warmup_iterations):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _ = model(dummy_input)

    # Synchronize before timing
    if device == "cuda":
        torch.cuda.synchronize()

    # Benchmark with CUDA events for precise timing
    latencies = []

    print(f"Benchmarking ({benchmark_iterations} iterations)...")
    with torch.no_grad():
        for _ in range(benchmark_iterations):
            if device == "cuda":
                # Use CUDA events for precise GPU timing
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)

                start_event.record()
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = model(dummy_input)
                end_event.record()

                torch.cuda.synchronize()
                latency_ms = start_event.elapsed_time(end_event)
            else:
                # CPU timing fallback
                import time
                start = time.perf_counter()
                _ = model(dummy_input)
                latency_ms = (time.perf_counter() - start) * 1000

            latencies.append(latency_ms)

    latencies = np.array(latencies)

    return {
        "mean_ms": float(np.mean(latencies)),
        "std_ms": float(np.std(latencies)),
        "min_ms": float(np.min(latencies)),
        "max_ms": float(np.max(latencies)),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
    }


def format_results(
    name: str,
    results: dict,
    target_mean_ms: float = 5.0,
    target_p99_ms: float = 10.0,
) -> str:
    """Format benchmark results for display.

    Args:
        name: Model name
        results: Results dictionary from benchmark_model
        target_mean_ms: Target mean latency in milliseconds
        target_p99_ms: Target P99 latency in milliseconds

    Returns:
        Formatted string
    """
    lines = [
        f"\n{'=' * 50}",
        f"Model: {name}",
        f"{'=' * 50}",
        f"  Mean:  {results['mean_ms']:6.2f} ms",
        f"  Std:   {results['std_ms']:6.2f} ms",
        f"  Min:   {results['min_ms']:6.2f} ms",
        f"  Max:   {results['max_ms']:6.2f} ms",
        f"  P50:   {results['p50_ms']:6.2f} ms",
        f"  P95:   {results['p95_ms']:6.2f} ms",
        f"  P99:   {results['p99_ms']:6.2f} ms",
        f"{'=' * 50}",
    ]

    # Check against targets
    mean_ok = results["mean_ms"] < target_mean_ms
    p99_ok = results["p99_ms"] < target_p99_ms

    if mean_ok and p99_ok:
        lines.append(f"  Status: PASS (target: mean<{target_mean_ms}ms, p99<{target_p99_ms}ms)")
    else:
        lines.append(f"  Status: FAIL (target: mean<{target_mean_ms}ms, p99<{target_p99_ms}ms)")
        if not mean_ok:
            lines.append(f"    - Mean latency exceeds {target_mean_ms}ms")
        if not p99_ok:
            lines.append(f"    - P99 latency exceeds {target_p99_ms}ms")

    return "\n".join(lines)


def create_v1_model(backbone: str = "resnet18", pretrained: bool = False):
    """Create V1 perception model."""
    from drone_racing.models.backbone import PerceptionModel
    return PerceptionModel(arch=backbone, pretrained=pretrained)


def create_v2_model(pretrained: bool = False, use_compile: bool = False):
    """Create V2 perception model."""
    from drone_racing.models.perception_v2 import PerceptionModelV2

    model = PerceptionModelV2(pretrained=pretrained, image_size=384)

    if use_compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("  Applied torch.compile optimization")
        except Exception as e:
            print(f"  Warning: torch.compile failed: {e}")

    return model


def main():
    parser = argparse.ArgumentParser(description="Benchmark perception model inference")
    parser.add_argument(
        "--version",
        type=str,
        default="v2",
        choices=["v1", "v2"],
        help="Model version to benchmark (v1=ResNet-18, v2=ConvNeXt-Nano)",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet18",
        choices=["resnet18", "mobilenetv3_large"],
        help="V1 backbone architecture (ignored for V2)",
    )
    parser.add_argument(
        "--compare-all",
        action="store_true",
        help="Benchmark all available models (V1 + V2)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for inference",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=50,
        help="Number of warmup iterations",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=200,
        help="Number of benchmark iterations",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to benchmark on",
    )
    parser.add_argument(
        "--use-compile",
        action="store_true",
        help="Use torch.compile optimization (V2 only)",
    )

    args = parser.parse_args()

    # Check device availability
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        args.device = "cpu"

    if args.device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")

    print(f"PyTorch Version: {torch.__version__}")
    print()

    # Define models to benchmark
    if args.compare_all:
        models_to_benchmark = [
            ("V1-ResNet18 (224x224)", "v1", "resnet18", 224, 5.0, 10.0),
            ("V1-MobileNetV3 (224x224)", "v1", "mobilenetv3_large", 224, 5.0, 10.0),
            ("V2-ConvNeXt-Nano (384x384)", "v2", None, 384, 2.0, 3.0),
        ]
    elif args.version == "v1":
        models_to_benchmark = [
            (f"V1-{args.backbone} (224x224)", "v1", args.backbone, 224, 5.0, 10.0),
        ]
    else:  # v2
        name = "V2-ConvNeXt-Nano (384x384)"
        if args.use_compile:
            name += " [compiled]"
        models_to_benchmark = [
            (name, "v2", None, 384, 2.0, 3.0),
        ]

    all_results = {}

    for name, version, backbone, image_size, target_mean, target_p99 in models_to_benchmark:
        print(f"\nBenchmarking {name}...")

        input_size = (args.batch_size, 3, image_size, image_size)
        print(f"  Input size: {input_size}")

        if version == "v1":
            model = create_v1_model(backbone=backbone, pretrained=False)
        else:
            model = create_v2_model(pretrained=False, use_compile=args.use_compile)

        results = benchmark_model(
            model,
            input_size=input_size,
            warmup_iterations=args.warmup,
            benchmark_iterations=args.iterations,
            device=args.device,
        )

        all_results[name] = {
            **results,
            "target_mean": target_mean,
            "target_p99": target_p99,
        }
        print(format_results(name, results, target_mean_ms=target_mean, target_p99_ms=target_p99))

        # Clear GPU memory between models
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()

    # Summary comparison if multiple models
    if len(all_results) > 1:
        print("\n" + "=" * 70)
        print("SUMMARY COMPARISON")
        print("=" * 70)
        print(f"{'Model':<35} {'Mean (ms)':<12} {'P99 (ms)':<12} {'Status'}")
        print("-" * 70)

        for name, results in all_results.items():
            mean_ok = results["mean_ms"] < results["target_mean"]
            p99_ok = results["p99_ms"] < results["target_p99"]
            status = "PASS" if (mean_ok and p99_ok) else "FAIL"
            print(f"{name:<35} {results['mean_ms']:<12.2f} {results['p99_ms']:<12.2f} {status}")

        print("=" * 70)
        print("\nTargets:")
        print("  V1 (ResNet-18, 224x224):     mean < 5ms,  p99 < 10ms")
        print("  V2 (ConvNeXt-Nano, 384x384): mean < 2ms,  p99 < 3ms")


if __name__ == "__main__":
    main()
