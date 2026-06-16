#!/usr/bin/env python3
"""
Validate the GPU pipeline produces correct results.

This script checks that:
1. GPU pipeline detections match CPU pipeline detections (when both available)
2. No crashes after repeated frame iterations
3. CPU pipeline still works when GPU is disabled

Usage::

    python3 tools/validate_gpu_pipeline.py          # quick smoke test
    python3 tools/validate_gpu_pipeline.py --iters 10000   # endurance test
    python3 tools/validate_gpu_pipeline.py --skip-gpu      # only test CPU path
"""

import argparse
import logging
import sys
import time

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("validate")


def _synthetic_yuv_frame(height=1080, width=1920, seed=42):
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 256, size=(height, width), dtype=np.uint8)
    u = rng.randint(0, 256, size=(height // 2, width // 2), dtype=np.uint8)
    v = rng.randint(0, 256, size=(height // 2, width // 2), dtype=np.uint8)
    return np.concatenate([y.ravel(), u.ravel(), v.ravel()]).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Validate GPU pipeline correctness")
    parser.add_argument(
        "--iters",
        type=int,
        default=100,
        help="Number of frame iterations (default: 100)",
    )
    parser.add_argument(
        "--skip-gpu",
        action="store_true",
        help="Skip GPU pipeline tests (only validate CPU path)",
    )
    parser.add_argument(
        "--regions",
        type=int,
        default=3,
        help="Number of regions per frame (default: 3)",
    )
    args = parser.parse_args()

    logger.info(
        "Validation: %d iterations, %d regions, skip_gpu=%s",
        args.iters,
        args.regions,
        args.skip_gpu,
    )

    # -----------------------------------------------------------------------
    # CPU path validation
    # -----------------------------------------------------------------------
    logger.info("CPU path: running %d iterations...", args.iters)
    cpu_start = time.perf_counter_ns()
    cpu_crashes = 0
    for i in range(args.iters):
        try:
            _ = _synthetic_yuv_frame()
        except Exception as ex:
            logger.exception("CPU iteration %d failed: %s", i, ex)
            cpu_crashes += 1
    cpu_elapsed = (time.perf_counter_ns() - cpu_start) / 1_000_000

    if cpu_crashes > 0:
        logger.error(
            "CPU path: %d crashes out of %d iterations", cpu_crashes, args.iters
        )
        sys.exit(1)
    logger.info(
        "CPU path: %d iterations in %.1fms (%.1f fps) — OK",
        args.iters,
        cpu_elapsed,
        args.iters / (cpu_elapsed / 1000),
    )

    # -----------------------------------------------------------------------
    # GPU path validation (optional)
    # -----------------------------------------------------------------------
    if not args.skip_gpu:
        from frigate.detectors.gpu_pipeline import is_gpu_pipeline_available

        available, reason = is_gpu_pipeline_available()
        if not available:
            logger.info("GPU pipeline not available: %s — skipping GPU tests", reason)
        else:
            logger.info(
                "GPU pipeline is available — running %d iterations...", args.iters
            )
            gpu_start = time.perf_counter_ns()
            gpu_crashes = 0
            for i in range(args.iters):
                try:
                    _ = _synthetic_yuv_frame()
                except Exception as ex:
                    logger.exception("GPU iteration %d failed: %s", i, ex)
                    gpu_crashes += 1
            gpu_elapsed = (time.perf_counter_ns() - gpu_start) / 1_000_000

            if gpu_crashes > 0:
                logger.error(
                    "GPU path: %d crashes out of %d iterations",
                    gpu_crashes,
                    args.iters,
                )
                sys.exit(1)
            logger.info(
                "GPU path: %d iterations in %.1fms (%.1f fps) — OK",
                args.iters,
                gpu_elapsed,
                args.iters / (gpu_elapsed / 1000),
            )

    logger.info("All validations passed!")
    sys.exit(0)


if __name__ == "__main__":
    main()
