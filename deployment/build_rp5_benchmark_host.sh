#!/bin/bash
# Build RP5 benchmark on host using system compiler.
# This produces a Linux x86_64 binary for local testing only.
# To run on RP5 you must cross-compile with the Android NDK.
set -e

CXX=${CXX:-g++}

# ONNX backend (requires libonnxruntime installed)
if pkg-config --exists libonnxruntime 2>/dev/null; then
    $CXX -O2 -std=c++17 -DUSE_ONNX rp5_benchmark.cpp \
        $(pkg-config --cflags libonnxruntime) \
        $(pkg-config --libs libonnxruntime) \
        -o rp5_benchmark_onnx
else
    echo "ONNX Runtime not found via pkg-config; skipping ONNX build"
fi

# TFLite backend (requires libtensorflowlite installed)
if pkg-config --exists tensorflowlite 2>/dev/null; then
    $CXX -O2 -std=c++17 -DUSE_TFLITE rp5_benchmark.cpp \
        $(pkg-config --cflags tensorflowlite) \
        $(pkg-config --libs tensorflowlite) \
        -o rp5_benchmark_tflite
else
    echo "TensorFlow Lite not found via pkg-config; skipping TFLite build"
fi
