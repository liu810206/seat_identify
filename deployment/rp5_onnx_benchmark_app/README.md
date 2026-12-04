# RP5 ONNX Benchmark Android App

This Android Studio project benchmarks the exported ONNX models on a Raspberry Pi 5
running AOSP 16. It uses **ONNX Runtime Mobile** from Maven Central, so you do not
need to build native libraries manually.

## How to install ONNX Runtime Mobile via Maven

Open `app/build.gradle.kts` and add this dependency:

```kotlin
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-mobile:1.19.0")
}
```

Gradle will download the AAR automatically from Maven Central. The AAR contains
`libonnxruntime.so` for all Android ABIs including `arm64-v8a`.

## Project structure

```
rp5_onnx_benchmark_app/
├── build.gradle.kts
├── settings.gradle.kts
├── gradle.properties
├── README.md
└── app/
    ├── build.gradle.kts
    └── src/main/
        ├── AndroidManifest.xml
        ├── java/com/example/rp5benchmark/MainActivity.java
        └── res/
            ├── layout/activity_main.xml
            └── values/strings.xml
```

## How to use

1. Open `rp5_onnx_benchmark_app` in Android Studio.
2. Let Gradle sync (it will download ONNX Runtime Mobile automatically).
3. Build and install the APK on your RP5:
   ```bash
   ./gradlew installDebug
   ```
4. Push the exported models and raw data to the device:
   ```bash
   adb push aosp_export_5sec_xgboost /sdcard/aosp_export_5sec_xgboost
   adb push aosp_export_5sec_randomforest /sdcard/aosp_export_5sec_randomforest
   adb push aosp_export_5sec_svm_rbf /sdcard/aosp_export_5sec_svm_rbf
   adb push aosp_export_5sec_mlp /sdcard/aosp_export_5sec_mlp
   adb push raw_data /sdcard/raw_data
   ```
5. Launch the app and tap **Run Benchmark**.
6. The app prints per-model latency statistics (mean, P50, P95, P99) on screen.

## Notes

- The app reads raw CSVs directly from `/sdcard/raw_data` or `/data/local/tmp/raw_data`.
- It standardizes features using `scaler_params.json` before feeding ONNX.
- Only the four ONNX models are benchmarked (XGBoost, RandomForest, SVM-RBF, MLP).
  For CNN and Transformer you need the TensorFlow Lite AAR:
  ```kotlin
  implementation("org.tensorflow:tensorflow-lite:2.16.1")
  ```
