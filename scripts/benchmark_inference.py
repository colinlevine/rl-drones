#!/usr/bin/env python3
"""Benchmark inference latency for perception models.

Measures GPU inference time using CUDA events for accurate timing.
Target: <10ms on RTX 4070 for real-time drone racing.

Usage:
    python scripts/benchmark_inference.py
    python scripts/benchmark_inference.py --backbone mobilenetv3_large
    python scripts/benchmark_inference.py --compare-all
"""

import argparse
from typing import Optional

import numpy as np
import torch

from drone_racing.models.backbone import PerceptionModel, BackboneArch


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


def format_results(name: str, results: dict, target_ms: float = 10.0) -> str:
    """Format benchmark results for display.

    Args:
        name: Model name
        results: Results dictionary from benchmark_model
        target_ms: Target latency in milliseconds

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
    mean_ok = results["mean_ms"] < target_ms / 2  # Target <5ms mean
    p99_ok = results["p99_ms"] < target_ms  # Target <10ms p99

    if mean_ok and p99_ok:
        lines.append(f"  Status: PASS (target: mean<{target_ms/2}ms, p99<{target_ms}ms)")
    else:
        lines.append(f"  Status: FAIL (target: mean<{target_ms/2}ms, p99<{target_ms}ms)")
        if not mean_ok:
            lines.append(f"    - Mean latency exceeds {target_ms/2}ms")
        if not p99_ok:
            lines.append(f"    - P99 latency exceeds {target_ms}ms")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Benchmark perception model inference")
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet18",
        choices=["resnet18", "mobilenetv3_large"],
        help="Backbone architecture to benchmark",
    )
    parser.add_argument(
        "--compare-all",
        action="store_true",
        help="Benchmark all available backbones",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for inference",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Input image size",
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
        "--target-ms",
        type=float,
        default=10.0,
        help="Target p99 latency in milliseconds",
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
    print(f"Input size: ({args.batch_size}, 3, {args.image_size}, {args.image_size})")
    print()

    input_size = (args.batch_size, 3, args.image_size, args.image_size)

    if args.compare_all:
        backbones = ["resnet18", "mobilenetv3_large"]
    else:
        backbones = [args.backbone]

    all_results = {}

    for backbone in backbones:
        print(f"\nBenchmarking {backbone}...")

        model = PerceptionModel(arch=backbone, pretrained=False)

        results = benchmark_model(
            model,
            input_size=input_size,
            warmup_iterations=args.warmup,
            benchmark_iterations=args.iterations,
            device=args.device,
        )

        all_results[backbone] = results
        print(format_results(backbone, results, target_ms=args.target_ms))

        # Clear GPU memory between models
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()

    # Summary comparison if multiple models
    if len(all_results) > 1:
        print("\n" + "=" * 50)
        print("SUMMARY COMPARISON")
        print("=" * 50)
        print(f"{'Model':<20} {'Mean (ms)':<12} {'P99 (ms)':<12} {'Status'}")
        print("-" * 50)

        for name, results in all_results.items():
            mean_ok = results["mean_ms"] < args.target_ms / 2
            p99_ok = results["p99_ms"] < args.target_ms
            status = "PASS" if (mean_ok and p99_ok) else "FAIL"
            print(f"{name:<20} {results['mean_ms']:<12.2f} {results['p99_ms']:<12.2f} {status}")


if __name__ == "__main__":
    main()
