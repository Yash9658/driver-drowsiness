#!/usr/bin/env python3
"""
Inference Benchmark — DrowsinessNet

Measures end-to-end latency and throughput of the full inference pipeline
(face detection + preprocessing + ONNX classification) to verify real-time
feasibility on the target hardware.

Usage:
    python benchmark.py
    python benchmark.py --model drowsiness_model.onnx --runs 500
"""

import os
import sys
import time
import argparse
import json
import platform
import statistics

import cv2
import numpy as np


INPUT_IMG_SIZE = 80


def parse_args():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_model = os.path.join(script_dir, "drowsiness_model.onnx")

    parser = argparse.ArgumentParser(description="Benchmark the drowsiness detection pipeline.")
    parser.add_argument("--model", default=default_model, help="Path to the ONNX model.")
    parser.add_argument("--runs", type=int, default=200, help="Number of inference runs (default: 200).")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup runs (default: 20).")
    parser.add_argument("--save-json", type=str, default=None, metavar="PATH",
                        help="Save structured benchmark results as JSON.")
    return parser.parse_args()


def generate_synthetic_face(size=200):
    """Generate a synthetic grayscale face-like image for benchmarking."""
    img = np.random.randint(80, 200, (size, size), dtype=np.uint8)
    # Add some structure so Haar cascade has something to work with
    cv2.circle(img, (size // 3, size // 3), size // 8, 50, -1)  # left eye
    cv2.circle(img, (2 * size // 3, size // 3), size // 8, 50, -1)  # right eye
    cv2.ellipse(img, (size // 2, 2 * size // 3), (size // 4, size // 6), 0, 0, 180, 50, -1)  # mouth
    return img


def benchmark_classification_only(model, n_runs, n_warmup):
    """Benchmark just the ONNX forward pass."""
    # Synthetic input matching training pre-processing
    fake_face = np.random.randint(0, 255, (INPUT_IMG_SIZE, INPUT_IMG_SIZE), dtype=np.uint8)
    blob = cv2.dnn.blobFromImage(
        fake_face,
        scalefactor=1.0 / 127.5,
        size=(INPUT_IMG_SIZE, INPUT_IMG_SIZE),
        mean=(127.5,),
        swapRB=False,
        crop=False,
    )

    # Warmup
    for _ in range(n_warmup):
        model.setInput(blob)
        model.forward()

    # Benchmark
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model.setInput(blob)
        model.forward()
        times.append((time.perf_counter() - t0) * 1000)

    return times


def benchmark_face_detection(n_runs, n_warmup):
    """Benchmark Haar cascade face detection."""
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    face_cascade = cv2.CascadeClassifier(cascade_path)

    # Use a 640x480 synthetic frame
    frame = np.random.randint(50, 200, (480, 640), dtype=np.uint8)

    # Warmup
    for _ in range(n_warmup):
        face_cascade.detectMultiScale(frame, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

    # Benchmark
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        face_cascade.detectMultiScale(frame, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
        times.append((time.perf_counter() - t0) * 1000)

    return times


def benchmark_full_pipeline(model, n_runs, n_warmup):
    """Benchmark the complete pipeline: detection + preprocess + classify."""
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    face_cascade = cv2.CascadeClassifier(cascade_path)

    # Create a synthetic 640x480 BGR frame with a face-like region
    frame = np.random.randint(50, 200, (480, 640, 3), dtype=np.uint8)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Pre-generate a face ROI (since Haar won't find faces in noise)
    face_roi = np.random.randint(0, 255, (INPUT_IMG_SIZE, INPUT_IMG_SIZE), dtype=np.uint8)

    # Warmup
    for _ in range(n_warmup):
        face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
        blob = cv2.dnn.blobFromImage(face_roi, 1.0 / 127.5, (INPUT_IMG_SIZE, INPUT_IMG_SIZE),
                                     (127.5,), False, False)
        model.setInput(blob)
        model.forward()

    # Benchmark
    times_detect = []
    times_preprocess = []
    times_classify = []

    for _ in range(n_runs):
        # Detection
        t0 = time.perf_counter()
        face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
        t1 = time.perf_counter()

        # Preprocessing
        resized = cv2.resize(face_roi, (INPUT_IMG_SIZE, INPUT_IMG_SIZE))
        blob = cv2.dnn.blobFromImage(resized, 1.0 / 127.5, (INPUT_IMG_SIZE, INPUT_IMG_SIZE),
                                     (127.5,), False, False)
        t2 = time.perf_counter()

        # Classification
        model.setInput(blob)
        model.forward()
        t3 = time.perf_counter()

        times_detect.append((t1 - t0) * 1000)
        times_preprocess.append((t2 - t1) * 1000)
        times_classify.append((t3 - t2) * 1000)

    return times_detect, times_preprocess, times_classify


def print_stats(name, times_ms):
    """Print and return timing statistics for a benchmark."""
    if not times_ms:
        return {}
    sorted_t = sorted(times_ms)
    mean = statistics.mean(sorted_t)
    std = statistics.stdev(sorted_t) if len(sorted_t) > 1 else 0.0
    p50 = statistics.median(sorted_t)
    p95 = sorted_t[min(len(sorted_t) - 1, int(0.95 * len(sorted_t)))]
    p99 = sorted_t[min(len(sorted_t) - 1, int(0.99 * len(sorted_t)))]
    fps = 1000.0 / mean if mean > 0 else float("inf")

    print(f"  {name:>20s}:  mean={mean:7.2f}ms  std={std:6.2f}ms  "
          f"p50={p50:7.2f}ms  p95={p95:7.2f}ms  p99={p99:7.2f}ms  → {fps:.0f} FPS")
    return {
        "mean_ms": round(mean, 3),
        "std_ms": round(std, 3),
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "p99_ms": round(p99, 3),
        "fps": round(fps, 1) if mean > 0 else 0.0,
    }


def main():
    args = parse_args()

    if not os.path.isfile(args.model):
        print(f"ERROR: Model not found: {args.model}")
        sys.exit(1)

    model = cv2.dnn.readNetFromONNX(args.model)
    print(f"✓ Loaded model: {args.model}")
    print(f"  Runs: {args.runs}  |  Warmup: {args.warmup}")
    print(f"  OpenCV: {cv2.__version__}")

    # 1. Classification only
    print("\n" + "=" * 80)
    print("  BENCHMARK: ONNX Classification Only")
    print("=" * 80)
    cls_times = benchmark_classification_only(model, args.runs, args.warmup)
    cls_stats = print_stats("Classification", cls_times)

    # 2. Face detection only
    print("\n" + "=" * 80)
    print("  BENCHMARK: Haar Cascade Face Detection")
    print("=" * 80)
    det_stats = {}
    try:
        det_times = benchmark_face_detection(args.runs, args.warmup)
        det_stats = print_stats("Face Detection", det_times)
    except Exception as e:
        print(f"  Skipped (Haar cascade not available): {e}")

    # 3. Full pipeline
    print("\n" + "=" * 80)
    print("  BENCHMARK: Full Pipeline (detect + preprocess + classify)")
    print("=" * 80)
    full_stats = {}
    try:
        td, tp, tc = benchmark_full_pipeline(model, args.runs, args.warmup)
        s_det = print_stats("Detection", td)
        s_pre = print_stats("Preprocessing", tp)
        s_cls = print_stats("Classification", tc)

        total = [d + p + c for d, p, c in zip(td, tp, tc)]
        s_tot = print_stats("TOTAL", total)
        full_stats = {"detection": s_det, "preprocessing": s_pre, "classification": s_cls, "total": s_tot}

        # Breakdown
        mean_total = statistics.mean(total)
        print(f"\n  Pipeline breakdown (mean):")
        print(f"    Detection     : {statistics.mean(td):6.2f}ms  ({statistics.mean(td)/mean_total*100:.0f}%)")
        print(f"    Preprocessing : {statistics.mean(tp):6.2f}ms  ({statistics.mean(tp)/mean_total*100:.0f}%)")
        print(f"    Classification: {statistics.mean(tc):6.2f}ms  ({statistics.mean(tc)/mean_total*100:.0f}%)")
    except Exception as e:
        print(f"  Skipped: {e}")

    # Verdict (report both full-pipeline and classification-only honestly)
    cls_mean = statistics.mean(cls_times)
    print("\n" + "=" * 80)
    if full_stats.get("total"):
        tot_mean = full_stats["total"]["mean_ms"]
        print(f"  Full pipeline: {1000/tot_mean:.1f} FPS ({tot_mean:.2f} ms/frame)")
    if cls_mean < 33.3:  # 30 FPS
        print(f"  ✅ Classification-only: {1000/cls_mean:.0f} FPS ({cls_mean:.2f} ms/frame)")
    elif cls_mean < 100:
        print(f"  ⚠ Classification-only marginal: {1000/cls_mean:.0f} FPS ({cls_mean:.2f} ms/frame)")
    else:
        print(f"  ❌ Classification-only too slow: {1000/cls_mean:.0f} FPS ({cls_mean:.2f} ms/frame)")
    print("=" * 80)

    if args.save_json:
        payload = {
            "model": args.model,
            "model_size_mb": round(os.path.getsize(args.model) / (1024 * 1024), 3),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "opencv_version": cv2.__version__,
            "runs": args.runs,
            "warmup": args.warmup,
            "classification_only": cls_stats,
            "face_detection_only": det_stats,
            "full_pipeline": full_stats,
        }
        out_dir = os.path.dirname(os.path.abspath(args.save_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"  ✓ Benchmark JSON saved → {args.save_json}")


if __name__ == "__main__":
    main()
