#!/usr/bin/env python3
"""RP5 / AOSP16 inference benchmark — runs inside Termux on the device.

No Android Studio, no NDK, no cross-compilation required.

Prerequisites (inside Termux):
    pkg install python python-pip
    pip install onnxruntime tflite-runtime pandas numpy

Usage:
    python3 rp5_benchmark_termux.py
    python3 rp5_benchmark_termux.py --data /sdcard/raw_data --models /sdcard
    python3 rp5_benchmark_termux.py --repeats 100 --warmup 10
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd


# ── Model registry ──────────────────────────────────────────────────────────
# Each entry: (tag, backend, model_filename, win_size)
# backend is "onnx" or "tflite"
MODELS = [
    ("XGBoost",      "onnx",   "model.onnx",              1.0),
    ("RandomForest", "onnx",   "model.onnx",              1.0),
    ("SVM-RBF",      "onnx",   "model.onnx",              1.0),
    ("MLP",          "onnx",   "model.onnx",              2.0),
    ("CNN",          "tflite", "cnn_model.tflite",        2.0),
    ("Transformer",  "tflite", "transformer_model.tflite", 2.0),
]

# Directory name mapping: tag -> export directory suffix
DIR_MAP = {
    "XGBoost":      "aosp_export_5sec_xgboost",
    "RandomForest": "aosp_export_5sec_randomforest",
    "SVM-RBF":      "aosp_export_5sec_svm_rbf",
    "MLP":          "aosp_export_5sec_mlp",
    "CNN":          "aosp_export_5sec_cnn",
    "Transformer":  "aosp_export_5sec_transformer",
}


def load_scaler_params(path):
    with open(path) as f:
        return json.load(f)


def load_windows(base_dir, win_size, features):
    """Load all *_win{win_size}.csv from base_dir/0/ and base_dir/1/."""
    suffix = f"_win{win_size}.csv"
    frames = []
    for label in ["0", "1"]:
        folder = os.path.join(base_dir, label)
        if not os.path.isdir(folder):
            continue
        for path in glob.glob(os.path.join(folder, f"*{suffix}")):
            try:
                df = pd.read_csv(path)
                if not df.empty:
                    frames.append(df)
            except Exception:
                continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).dropna().drop_duplicates()
    # Ensure all features exist
    missing = [f for f in features if f not in df.columns]
    if missing:
        print(f"  WARNING: missing features {missing}, filling with 0")
        for f in missing:
            df[f] = 0.0
    return df


def standardize(X, mean, scale):
    return (X - np.asarray(mean)) / np.asarray(scale)


def percentile(sorted_arr, p):
    idx = int(p / 100.0 * (len(sorted_arr) - 1))
    return sorted_arr[idx]


# ── ONNX backend ────────────────────────────────────────────────────────────
def benchmark_onnx(model_path, X_s, repeats, warmup):
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    session = ort.InferenceSession(model_path, sess_options=sess_opts,
                                   providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    # Warmup
    for _ in range(warmup):
        session.run(None, {input_name: X_s[:1].astype(np.float32)})

    latencies = []
    for _ in range(repeats):
        for i in range(len(X_s)):
            x = X_s[i:i+1].astype(np.float32)
            t0 = time.perf_counter()
            session.run(None, {input_name: x})
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)

    latencies = np.sort(np.array(latencies))
    return {
        "mean": float(np.mean(latencies)),
        "std": float(np.std(latencies)),
        "p50": float(percentile(latencies, 50)),
        "p95": float(percentile(latencies, 95)),
        "p99": float(percentile(latencies, 99)),
        "total_ms": float(np.sum(latencies)),
        "n_inferences": len(latencies),
    }


# ── TFLite backend ──────────────────────────────────────────────────────────
def benchmark_tflite(model_path, X_s, repeats, warmup):
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter

    interpreter = Interpreter(model_path=model_path, num_threads=1)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_idx = interpreter.get_output_details()[0]["index"]

    # Warmup
    for _ in range(warmup):
        interpreter.set_tensor(input_details["index"], X_s[:1].astype(np.float32))
        interpreter.invoke()

    latencies = []
    for _ in range(repeats):
        for i in range(len(X_s)):
            x = X_s[i:i+1].astype(np.float32)
            interpreter.set_tensor(input_details["index"], x)
            t0 = time.perf_counter()
            interpreter.invoke()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)

    latencies = np.sort(np.array(latencies))
    return {
        "mean": float(np.mean(latencies)),
        "std": float(np.std(latencies)),
        "p50": float(percentile(latencies, 50)),
        "p95": float(percentile(latencies, 95)),
        "p99": float(percentile(latencies, 99)),
        "total_ms": float(np.sum(latencies)),
        "n_inferences": len(latencies),
    }


def main():
    parser = argparse.ArgumentParser(
        description="RP5/AOSP16 inference benchmark (runs inside Termux)."
    )
    parser.add_argument("--data", default="/sdcard/raw_data",
                        help="Raw data directory (default: /sdcard/raw_data)")
    parser.add_argument("--models", default="/sdcard",
                        help="Base directory containing aosp_export_5sec_* folders")
    parser.add_argument("--repeats", type=int, default=100,
                        help="Inference repeats per window (default: 100)")
    parser.add_argument("--warmup", type=int, default=10,
                        help="Warmup inferences before timing (default: 10)")
    parser.add_argument("--output", default="rp5_benchmark_results.csv",
                        help="Output CSV file")
    args = parser.parse_args()

    results = []

    for tag, backend, model_file, win_size in MODELS:
        dir_name = DIR_MAP[tag]
        model_dir = os.path.join(args.models, dir_name)
        model_path = os.path.join(model_dir, model_file)
        scaler_path = os.path.join(model_dir, "scaler_params.json")

        if not os.path.isfile(model_path):
            print(f"\n[{tag}] SKIP — model not found: {model_path}")
            continue
        if not os.path.isfile(scaler_path):
            print(f"\n[{tag}] SKIP — scaler not found: {scaler_path}")
            continue

        print(f"\n{'='*60}")
        print(f"[{tag}] backend={backend}  win={win_size}s")
        print(f"  model:   {model_path}")
        print(f"  scaler:  {scaler_path}")

        sp = load_scaler_params(scaler_path)
        features = sp["features"]
        print(f"  features: {len(features)}")

        df = load_windows(args.data, win_size, features)
        if df.empty:
            print("  SKIP — no data found")
            continue
        print(f"  windows:  {len(df)}")

        X = df[features].values.astype(np.float32)
        X_s = standardize(X, sp["mean"], sp["scale"]).astype(np.float32)

        if backend == "onnx":
            stats = benchmark_onnx(model_path, X_s, args.repeats, args.warmup)
        else:
            stats = benchmark_tflite(model_path, X_s, args.repeats, args.warmup)

        print(f"  inferences: {stats['n_inferences']}")
        print(f"  mean:  {stats['mean']:.3f} ms")
        print(f"  std:   {stats['std']:.3f} ms")
        print(f"  P50:   {stats['p50']:.3f} ms")
        print(f"  P95:   {stats['p95']:.3f} ms")
        print(f"  P99:   {stats['p99']:.3f} ms")
        print(f"  total: {stats['total_ms']:.1f} ms")

        results.append({
            "model": tag,
            "backend": backend,
            "window_size": win_size,
            "num_features": len(features),
            "num_windows": len(df),
            "repeats": args.repeats,
            "mean_ms": stats["mean"],
            "std_ms": stats["std"],
            "p50_ms": stats["p50"],
            "p95_ms": stats["p95"],
            "p99_ms": stats["p99"],
            "total_ms": stats["total_ms"],
        })

    if results:
        out_df = pd.DataFrame(results)
        out_df.to_csv(args.output, index=False)
        print(f"\nSaved results to {args.output}")
        print(out_df[["model", "backend", "mean_ms", "p50_ms", "p95_ms", "p99_ms"]].to_string(index=False))
    else:
        print("\nNo models were benchmarked.")


if __name__ == "__main__":
    main()