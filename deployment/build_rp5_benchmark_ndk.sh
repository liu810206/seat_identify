#!/bin/bash
# Cross-compile RP5 benchmark for Android arm64-v8a using the NDK.
# Set ANDROID_NDK to your NDK path before running.
set -e

ANDROID_NDK=${ANDROID_NDK:-$HOME/Android/Sdk/ndk/27.0.11718014}
TOOLCHAIN=$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64
CXX=$TOOLCHAIN/bin/aarch64-linux-android35-clang++
SYSROOT=$TOOLCHAIN/sysroot

if [ ! -f "$CXX" ]; then
    echo "NDK compiler not found: $CXX"
    echo "Please set ANDROID_NDK to a valid Android NDK path"
    exit 1
fi

# ONNX backend
ONNX_INC=${ONNX_INC:-$HOME/onnxruntime/include}
ONNX_LIB=${ONNX_LIB:-$HOME/onnxruntime/lib}
if [ -d "$ONNX_INC" ] && [ -f "$ONNX_LIB/libonnxruntime.so" ]; then
    $CXX -O2 -std=c++17 -DUSE_ONNX rp5_benchmark.cpp \
        -I$ONNX_INC -L$ONNX_LIB -lonnxruntime \
        -o rp5_benchmark_onnx
    echo "Built rp5_benchmark_onnx"
else
    echo "ONNX Runtime headers/library not found; skipping"
fi

# TFLite backend
TFLITE_INC=${TFLITE_INC:-$HOME/tflite/include}
TFLITE_LIB=${TFLITE_LIB:-$HOME/tflite/lib}
if [ -d "$TFLITE_INC" ] && [ -f "$TFLITE_LIB/libtensorflowlite.so" ]; then
    $CXX -O2 -std=c++17 -DUSE_TFLITE rp5_benchmark.cpp \
        -I$TFLITE_INC -L$TFLITE_LIB -ltensorflowlite \
        -o rp5_benchmark_tflite
    echo "Built rp5_benchmark_tflite"
else
    echo "TensorFlow Lite headers/library not found; skipping"
fi
