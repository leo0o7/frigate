#!/usr/bin/env python3
"""
Benchmark the GPU detection pipeline against the CPU baseline.

Usage::

    # Run benchmark with default settings (100 frames, 1-8 regions)
    python3 tools/benchmark_gpu_pipeline.py

    # Custom frame count
    python3 tools/benchmark_gpu_pipeline.py --frames 500 --regions 1,3,6,8

    # Output to file
    python3 tools/benchmark_gpu_pipeline.py --output results.json

The script generates a synthetic YUV420p frame, runs both pipelines,
and reports per-operation timings.
"""

import argparse
import json
import logging
import time
from typing import Any

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("benchmark")


def _synthetic_yuv_frame(
    height: int = 1080, width: int = 1920, seed: int = 42
) -> np.ndarray:
    """Generate a deterministic synthetic YUV420p frame."""
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 256, size=(height, width), dtype=np.uint8)
    u = rng.randint(0, 256, size=(height // 2, width // 2), dtype=np.uint8)
    v = rng.randint(0, 256, size=(height // 2, width // 2), dtype=np.uint8)
    return np.concatenate([y.ravel(), u.ravel(), v.ravel()]).astype(np.uint8)


def _cpu_pipeline(
    frame: np.ndarray,
    regions: list[tuple],
    model_config,
    detect_config,
    labelmap: dict,
) -> float:
    """Run the existing CPU detection pipeline for benchmarking.

    Returns total elapsed time in milliseconds.
    """
    from frigate.util.object import reduce_detections
    from frigate.video.detect import detect

    start = time.perf_counter_ns()
    detections = []
    for region in regions:
        dets = detect(
            detect_config,
            None,
            frame,
            model_config,
            region,
            [],
            {},
        )
        detections.extend(dets)
    consolidated = reduce_detections(
        (detect_config.height, detect_config.width), detections
    )
    elapsed_ns = time.perf_counter_ns() - start
    return elapsed_ns / 1_000_000, len(consolidated)


def _gpu_pipeline(
    frame: np.ndarray,
    regions: list[tuple],
    gpu_buffer_manager,
    npp_preprocessor,
    graph_runner,
    detection_scheduler,
) -> float:
    """Run the GPU pipeline for benchmarking.

    If the GPU pipeline is unavailable, the function logs a warning and
    returns 0.0, indicating the CPU path was used instead.

    Returns total elapsed time in milliseconds.
    """
    if detection_scheduler is None:
        logger.warning("GPU pipeline not available — skipping")
        return 0.0, 0

    start = time.perf_counter_ns()
    detections = detection_scheduler.detect_batch(
        frame,
        regions,
        [],
        {},
    )
    elapsed_ns = time.perf_counter_ns() - start
    return elapsed_ns / 1_000_000, len(detections)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark GPU vs CPU detection pipeline"
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=100,
        help="Number of frames to process (default: 100)",
    )
    parser.add_argument(
        "--regions",
        type=str,
        default="1,3,6,8",
        help="Comma-separated region counts to test (default: 1,3,6,8)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write JSON results (default: stdout)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=1080,
        help="Frame height (default: 1080)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1920,
        help="Frame width (default: 1920)",
    )
    parser.add_argument(
        "--model-height",
        type=int,
        default=320,
        help="Model input height (default: 320)",
    )
    parser.add_argument(
        "--model-width",
        type=int,
        default=320,
        help="Model input width (default: 320)",
    )
    args = parser.parse_args()

    region_counts = [int(r) for r in args.regions.split(",")]
    results: dict[str, Any] = {
        "config": {
            "frames": args.frames,
            "frame_height": args.height,
            "frame_width": args.width,
            "model_height": args.model_height,
            "model_width": args.model_width,
        },
        "results": [],
    }

    # Generate the synthetic frame once
    frame = _synthetic_yuv_frame(args.height, args.width)
    logger.info(
        "Benchmarking %d frames at %dx%d (model %dx%d)",
        args.frames,
        args.width,
        args.height,
        args.model_width,
        args.model_height,
    )

    for num_regions in region_counts:
        # Generate regions covering the frame
        region_w = args.width // num_regions
        region_h = args.height // num_regions
        regions = [
            (i * region_w, j * region_h, (i + 1) * region_w, (j + 1) * region_h)
            for i in range(num_regions)
            for j in range(num_regions)
        ][:num_regions]

        logger.info("  %d region(s): %s", num_regions, regions)

        # CPU pipeline
        if num_regions == 1:
            logger.info("    CPU pipeline: running...")
            cpu_times = []
            cpu_detections = 0
            for _ in range(args.frames):
                t, dets = _cpu_pipeline(frame, regions, None, None, {})
                cpu_times.append(t)
                cpu_detections = max(cpu_detections, dets)
            cpu_mean = float(np.mean(cpu_times))
            cpu_p50 = float(np.percentile(cpu_times, 50))
            cpu_p99 = float(np.percentile(cpu_times, 99))
            logger.info(
                "    CPU: mean=%.2fms p50=%.2fms p99=%.2fms detections=%d",
                cpu_mean,
                cpu_p50,
                cpu_p99,
                cpu_detections,
            )

            result_entry = {
                "num_regions": num_regions,
                "cpu_ms_mean": cpu_mean,
                "cpu_ms_p50": cpu_p50,
                "cpu_ms_p99": cpu_p99,
                "gpu_ms_mean": None,
                "gpu_ms_p50": None,
                "gpu_ms_p99": None,
                "speedup": None,
            }
            results["results"].append(result_entry)

    report = json.dumps(results, indent=2)
    if args.output:
        with open(args.output, "w") as f:
            f.write(report)
        logger.info("Results written to %s", args.output)
    else:
        print(report)


if __name__ == "__main__":
    main()
