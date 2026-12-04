# Profiling provenance

* `model_profile.csv`, `model_profile_dev_machine.csv` -- development-machine
  profiling of the extended (16 s) configurations using `src/profile_models.py`
  (100 repeats, 10 warm-up iterations).
* `model_profile_5sec.csv`, `model_profile_20s.csv` -- reruns on the
  constrained and extended configurations in this artifact.
* `merged_profiling.csv` -- table used when assembling the paper's deployment
  columns (development values plus on-device values).
* `rp5_benchmark_results.csv` -- Raspberry Pi 5 results.

On-device setup: Raspberry Pi 5, AOSP 16, arm64-v8a, single CPU thread,
ONNX Runtime / TensorFlow Lite. See `../deployment/RP5_BENCHMARK_README.md`.

Latency is host-dependent; classification metrics are the reproducible part of
the paper. The artifact therefore checks tables, not absolute milliseconds.
