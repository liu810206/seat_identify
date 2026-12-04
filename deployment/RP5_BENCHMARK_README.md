# RP5 / AOSP16 Inference Benchmark

## Files you need on the RP5

Copy the whole `aosp_export_5sec_*` directories and the raw data tree to the RP5:

```bash
adb push aosp_export_5sec_* /data/local/tmp/
adb push raw_data /data/local/tmp/
adb push rp5_benchmark.cpp /data/local/tmp/
```

## Build

You need either ONNX Runtime Mobile or TensorFlow Lite built/installed for
Android arm64-v8a.

### ONNX models (RandomForest, SVM-RBF, XGBoost, MLP)

```bash
$CXX -O2 -std=c++17 -DUSE_ONNX rp5_benchmark.cpp \
    -I/path/to/onnxruntime/include \
    -L/path/to/onnxruntime/lib -lonnxruntime \
    -o rp5_benchmark_onnx
```

### TFLite models (CNN, Transformer)

```bash
$CXX -O2 -std=c++17 -DUSE_TFLITE rp5_benchmark.cpp \
    -I/path/to/tensorflow/lite/tools/pip_package/include \
    -L/path/to/tensorflow/lite -ltensorflowlite \
    -o rp5_benchmark_tflite
```

## Run

### XGBoost (5sec, win=1.0, 15 features)

```bash
./rp5_benchmark_onnx \
    --model /data/local/tmp/aosp_export_5sec_xgboost/model.onnx \
    --params /data/local/tmp/aosp_export_5sec_xgboost/scaler_params.json \
    --data /data/local/tmp/raw_data \
    --win 1.0 --backend onnx --repeats 100 --warmup 10
```

### RandomForest (5sec, win=1.0, 15 features)

```bash
./rp5_benchmark_onnx \
    --model /data/local/tmp/aosp_export_5sec_randomforest/model.onnx \
    --params /data/local/tmp/aosp_export_5sec_randomforest/scaler_params.json \
    --data /data/local/tmp/raw_data \
    --win 1.0 --backend onnx --repeats 100 --warmup 10
```

### SVM-RBF (5sec, win=1.0, 15 features)

```bash
./rp5_benchmark_onnx \
    --model /data/local/tmp/aosp_export_5sec_svm_rbf/model.onnx \
    --params /data/local/tmp/aosp_export_5sec_svm_rbf/scaler_params.json \
    --data /data/local/tmp/raw_data \
    --win 1.0 --backend onnx --repeats 100 --warmup 10
```

### MLP (5sec, win=2.0, 1 feature)

```bash
./rp5_benchmark_onnx \
    --model /data/local/tmp/aosp_export_5sec_mlp/model.onnx \
    --params /data/local/tmp/aosp_export_5sec_mlp/scaler_params.json \
    --data /data/local/tmp/raw_data \
    --win 2.0 --backend onnx --repeats 100 --warmup 10
```

### CNN (5sec, win=2.0, 10 features)

```bash
./rp5_benchmark_tflite \
    --model /data/local/tmp/aosp_export_5sec_cnn/cnn_model.tflite \
    --params /data/local/tmp/aosp_export_5sec_cnn/scaler_params.json \
    --data /data/local/tmp/raw_data \
    --win 2.0 --backend tflite --repeats 100 --warmup 10
```

### Transformer (5sec, win=2.0, 10 features)

```bash
./rp5_benchmark_tflite \
    --model /data/local/tmp/aosp_export_5sec_transformer/transformer_model.tflite \
    --params /data/local/tmp/aosp_export_5sec_transformer/scaler_params.json \
    --data /data/local/tmp/raw_data \
    --win 2.0 --backend tflite --repeats 100 --warmup 10
```

## Output

The benchmark prints:
- number of features and loaded windows
- total inference count
- mean / std / P50 / P95 / P99 per-window latency in ms
- per-subject latency mean and std

## Notes

- The harness reads raw CSVs directly, so you do not need Python on the RP5.
- Standardization is done in C++ using the values in `scaler_params.json`.
- For ONNX, the default output node name is `output_label` (skl2onnx default).
  If your model uses a different output name, change `output_names` in
  `rp5_benchmark.cpp`.
- For TFLite, the model has one float input and one float output.
