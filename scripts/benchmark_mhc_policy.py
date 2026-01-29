#!/usr/bin/env python3
"""Benchmark mHC Policy efficiency for real-time drone control.

Verifies efficiency targets for 100-500Hz control on RTX 4070 / Orin NX:
  1. P99 Latency <1.5ms on 4070 (policy only)
  2. Sinkhorn Ops: Pure GPU (no CPU sync during forward)
  3. Exportability: Successful torch.onnx.export
  4. Stream Overhead: 4 streams vs MLP <2x slowdown

CRITICAL: torch.compile is REQUIRED for production. Without it, mHC is ~11x
slower than MLP. With torch.compile, mHC is actually FASTER than MLP.

Usage:
    python scripts/benchmark_mhc_policy.py
    python scripts/benchmark_mhc_policy.py --no-compile  # Test uncompiled (slow)
    python scripts/benchmark_mhc_policy.py --export-onnx
"""

import argparse
import inspect
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

# Add project to path for direct execution
sys.path.insert(0, str(Path(__file__).parent.parent))

from drone_racing.rl.mhc_policy import (
    mHCPolicyNetwork,
    sinkhorn_knopp,
    create_mhc_policy,
)


def benchmark_latency(
    model: torch.nn.Module,
    input_dim: int = 150,
    warmup_iterations: int = 100,
    benchmark_iterations: int = 500,
    device: str = "cuda",
) -> dict:
    """Benchmark model inference latency using CUDA events."""
    model = model.to(device) if not next(model.parameters()).is_cuda else model
    model.eval()

    dummy_input = torch.randn(1, input_dim, device=device)

    # Warmup (important for torch.compile)
    with torch.no_grad():
        for _ in range(warmup_iterations):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _ = model(dummy_input)

    if device == "cuda":
        torch.cuda.synchronize()

    # Benchmark
    latencies = []
    with torch.no_grad():
        for _ in range(benchmark_iterations):
            if device == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)

                start_event.record()
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _ = model(dummy_input)
                end_event.record()

                torch.cuda.synchronize()
                latency_ms = start_event.elapsed_time(end_event)
            else:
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


def check_sinkhorn_implementation() -> dict:
    """Verify Sinkhorn implementation meets efficiency requirements."""
    results = {
        "fixed_iterations": True,
        "pure_gpu": True,
        "no_convergence_loop": True,
        "issues": [],
    }

    # Check source code
    src = inspect.getsource(sinkhorn_knopp)

    # Check for "while" loops (convergence-based)
    if "while " in src:
        results["no_convergence_loop"] = False
        results["issues"].append("Contains 'while' loop - may have variable latency")

    # Check for .cpu() calls
    if ".cpu()" in src or ".numpy()" in src:
        results["pure_gpu"] = False
        results["issues"].append("Contains .cpu() or .numpy() calls")

    # Check iteration count is fixed
    if "while " in src and ("epsilon" in src.lower() or "converge" in src.lower()):
        results["fixed_iterations"] = False
        results["issues"].append("Uses convergence-based stopping")

    # Test GPU operations stay on GPU
    if torch.cuda.is_available():
        log_alpha = torch.randn(4, 4, device="cuda")
        P = sinkhorn_knopp(log_alpha, num_iters=3)
        if not P.is_cuda:
            results["pure_gpu"] = False
            results["issues"].append("Output not on CUDA")

    return results


def test_onnx_export(input_dim: int = 150) -> dict:
    """Test ONNX export compatibility."""
    results = {"exportable": False, "error": None, "file_size_kb": 0}

    # Create model with unrolled Sinkhorn for export
    model = mHCPolicyNetwork(
        input_dim=input_dim,
        hidden_dim=256,
        num_streams=4,
        num_layers=3,
        use_unrolled_sinkhorn=True,
    )
    model.eval()

    dummy_input = torch.randn(1, input_dim)

    try:
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            torch.onnx.export(
                model,
                dummy_input,
                f.name,
                input_names=["state"],
                output_names=["action"],
                dynamic_axes={"state": {0: "batch"}, "action": {0: "batch"}},
                opset_version=17,
                do_constant_folding=True,
            )
            results["exportable"] = True
            results["file_size_kb"] = Path(f.name).stat().st_size / 1024
            Path(f.name).unlink()

    except Exception as e:
        results["error"] = str(e)

    return results


def benchmark_stream_overhead(
    input_dim: int = 150,
    hidden_dim: int = 256,
    iterations: int = 500,
    device: str = "cuda",
    use_compile: bool = True,
) -> dict:
    """Compare mHC (4 streams) vs simple MLP baseline."""

    # mHC Policy (compiled)
    if use_compile:
        mhc_policy = create_mhc_policy(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_streams=4,
            num_layers=3,
            compile_mode="reduce-overhead",
            device=device,
        )
    else:
        mhc_policy = mHCPolicyNetwork(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_streams=4,
            num_layers=3,
        ).to(device).eval()

    # Simple MLP baseline
    class SimpleMLP(torch.nn.Module):
        def __init__(self, input_dim, hidden_dim, action_dim):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(input_dim, hidden_dim),
                torch.nn.LayerNorm(hidden_dim),
                torch.nn.GELU(),
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.LayerNorm(hidden_dim),
                torch.nn.GELU(),
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.LayerNorm(hidden_dim),
                torch.nn.GELU(),
                torch.nn.Linear(hidden_dim, action_dim),
                torch.nn.Tanh(),
            )

        def forward(self, x):
            return self.net(x)

    mlp_policy = SimpleMLP(input_dim, hidden_dim, 4).to(device).eval()

    # Benchmark both
    mhc_results = benchmark_latency(
        mhc_policy, input_dim, benchmark_iterations=iterations, device=device
    )
    mlp_results = benchmark_latency(
        mlp_policy, input_dim, benchmark_iterations=iterations, device=device
    )

    # Count parameters
    mhc_params = sum(p.numel() for p in mhc_policy.parameters())
    mlp_params = sum(p.numel() for p in mlp_policy.parameters())

    overhead_ratio = mhc_results["p99_ms"] / mlp_results["p99_ms"]

    return {
        "mhc_mean_ms": mhc_results["mean_ms"],
        "mhc_p99_ms": mhc_results["p99_ms"],
        "mlp_mean_ms": mlp_results["mean_ms"],
        "mlp_p99_ms": mlp_results["p99_ms"],
        "overhead_ratio": overhead_ratio,
        "mhc_params": mhc_params,
        "mlp_params": mlp_params,
        "acceptable": overhead_ratio < 2.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark mHC Policy efficiency")
    parser.add_argument(
        "--iterations", type=int, default=500, help="Benchmark iterations"
    )
    parser.add_argument(
        "--warmup", type=int, default=100, help="Warmup iterations"
    )
    parser.add_argument(
        "--device", type=str, default="cuda", help="Device to benchmark on"
    )
    parser.add_argument(
        "--export-onnx", action="store_true", help="Test ONNX export"
    )
    parser.add_argument(
        "--no-compile", action="store_true", help="Disable torch.compile (slow!)"
    )
    parser.add_argument(
        "--input-dim", type=int, default=150, help="Input state dimension"
    )

    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        args.device = "cpu"

    print("=" * 70)
    print("mHC POLICY EFFICIENCY BENCHMARK")
    print("=" * 70)

    if args.device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"Input Dimension: {args.input_dim}D")
    print(f"torch.compile: {'DISABLED' if args.no_compile else 'ENABLED'}")
    print()

    if args.no_compile:
        print("WARNING: Running without torch.compile. Expect ~10x slower results!")
        print()

    results = {}

    # =========================================================================
    # Test 1: Sinkhorn Implementation
    # =========================================================================
    print("-" * 70)
    print("TEST 1: Sinkhorn Implementation Check")
    print("-" * 70)

    sinkhorn_results = check_sinkhorn_implementation()

    print(f"  Fixed iterations: {sinkhorn_results['fixed_iterations']}")
    print(f"  Pure GPU ops: {sinkhorn_results['pure_gpu']}")
    print(f"  No convergence loop: {sinkhorn_results['no_convergence_loop']}")
    if sinkhorn_results["issues"]:
        for issue in sinkhorn_results["issues"]:
            print(f"    - {issue}")

    all_sinkhorn_pass = all([
        sinkhorn_results["fixed_iterations"],
        sinkhorn_results["pure_gpu"],
        sinkhorn_results["no_convergence_loop"],
    ])
    results["sinkhorn"] = all_sinkhorn_pass
    print(f"\n  Status: {'PASS' if all_sinkhorn_pass else 'FAIL'}")

    # =========================================================================
    # Test 2: Policy Latency
    # =========================================================================
    print()
    print("-" * 70)
    print("TEST 2: Policy Inference Latency")
    print("-" * 70)
    print(f"Target: P99 < 1.5ms on RTX 4070")
    print()

    use_compile = not args.no_compile

    if use_compile:
        print("  Creating compiled policy...")
        policy = create_mhc_policy(
            input_dim=args.input_dim,
            compile_mode="reduce-overhead",
            device=args.device,
        )
    else:
        policy = mHCPolicyNetwork(input_dim=args.input_dim).to(args.device).eval()

    latency_results = benchmark_latency(
        policy,
        args.input_dim,
        warmup_iterations=args.warmup,
        benchmark_iterations=args.iterations,
        device=args.device,
    )

    print(f"  Mean:  {latency_results['mean_ms']:.3f} ms")
    print(f"  Std:   {latency_results['std_ms']:.3f} ms")
    print(f"  P95:   {latency_results['p95_ms']:.3f} ms")
    print(f"  P99:   {latency_results['p99_ms']:.3f} ms")
    print(f"  Max:   {latency_results['max_ms']:.3f} ms")

    latency_pass = latency_results["p99_ms"] < 1.5
    results["latency"] = latency_pass
    print(f"\n  Status: {'PASS' if latency_pass else 'FAIL'} (P99 < 1.5ms)")

    # =========================================================================
    # Test 3: Stream Overhead
    # =========================================================================
    print()
    print("-" * 70)
    print("TEST 3: Stream Overhead vs MLP")
    print("-" * 70)
    print("Target: 4-stream mHC < 2x slowdown vs simple MLP")
    print()

    overhead_results = benchmark_stream_overhead(
        input_dim=args.input_dim,
        iterations=args.iterations,
        device=args.device,
        use_compile=use_compile,
    )

    print(f"  mHC Mean:  {overhead_results['mhc_mean_ms']:.3f} ms ({overhead_results['mhc_params']:,} params)")
    print(f"  mHC P99:   {overhead_results['mhc_p99_ms']:.3f} ms")
    print(f"  MLP Mean:  {overhead_results['mlp_mean_ms']:.3f} ms ({overhead_results['mlp_params']:,} params)")
    print(f"  MLP P99:   {overhead_results['mlp_p99_ms']:.3f} ms")
    print(f"  Overhead:  {overhead_results['overhead_ratio']:.2f}x")

    results["overhead"] = overhead_results["acceptable"]
    print(f"\n  Status: {'PASS' if overhead_results['acceptable'] else 'FAIL'} (< 2.0x)")

    # =========================================================================
    # Test 4: ONNX Export (optional)
    # =========================================================================
    if args.export_onnx:
        print()
        print("-" * 70)
        print("TEST 4: ONNX Exportability")
        print("-" * 70)
        print("Target: Successful export with unrolled Sinkhorn")
        print()

        onnx_results = test_onnx_export(args.input_dim)

        print(f"  Exportable: {onnx_results['exportable']}")
        if onnx_results["exportable"]:
            print(f"  File Size: {onnx_results['file_size_kb']:.1f} KB")
        if onnx_results["error"]:
            print(f"  Error: {onnx_results['error']}")

        results["onnx"] = onnx_results["exportable"]
        print(f"\n  Status: {'PASS' if onnx_results['exportable'] else 'FAIL'}")
    else:
        results["onnx"] = None

    # =========================================================================
    # Summary
    # =========================================================================
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    # Filter out None results
    active_results = {k: v for k, v in results.items() if v is not None}
    all_pass = all(active_results.values())

    print(f"{'Test':<30} {'Result':<15} {'Target':<20} {'Status'}")
    print("-" * 70)

    test_info = [
        ("Sinkhorn Implementation", "OK" if results["sinkhorn"] else "Issues", "Fixed 3 iters, GPU", results["sinkhorn"]),
        ("Policy P99 Latency", f"{latency_results['p99_ms']:.3f}ms", "< 1.5ms", results["latency"]),
        ("Stream Overhead", f"{overhead_results['overhead_ratio']:.2f}x", "< 2.0x", results["overhead"]),
    ]

    if results["onnx"] is not None:
        test_info.append(("ONNX Export", "Yes" if results["onnx"] else "No", "Exportable", results["onnx"]))

    for name, result, target, passed in test_info:
        status = "PASS" if passed else "FAIL"
        print(f"{name:<30} {result:<15} {target:<20} {status}")

    print("-" * 70)
    print(f"\nOverall: {'ALL TESTS PASSED' if all_pass else 'SOME TESTS FAILED'}")

    if all_pass:
        print("\nmHC Policy is ready for 100-500Hz real-time control!")
        if use_compile:
            print("Note: torch.compile is REQUIRED for these results.")
    else:
        if args.no_compile:
            print("\nRe-run WITHOUT --no-compile to see production performance.")
        else:
            print("\nAddress failing tests before deployment.")

    return 0 if all_pass else 1


if __name__ == "__main__":
    exit(main())
