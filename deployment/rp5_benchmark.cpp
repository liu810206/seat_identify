/*
 * RP5 / AOSP16 inference benchmark harness.
 *
 * Reads raw window CSVs from a directory tree (same layout as raw_data/0/ and
 * raw_data/1/), loads ONNX or TFLite models, standardizes features using the
 * generated *_params.h files, and reports per-window and per-subject latency
 * statistics.
 *
 * Build (example paths, adjust to your AOSP tree / NDK):
 *   ONNX:
 *     $CXX -O2 -std=c++17 rp5_benchmark.cpp \
 *         -I/path/to/onnxruntime/include \
 *         -L/path/to/onnxruntime/lib -lonnxruntime \
 *         -o rp5_benchmark_onnx
 *   TFLite:
 *     $CXX -O2 -std=c++17 rp5_benchmark.cpp \
 *         -I/path/to/tensorflow/lite/tools/pip_package/include \
 *         -L/path/to/tensorflow/lite -ltensorflowlite \
 *         -o rp5_benchmark_tflite
 *
 * Run:
 *   ./rp5_benchmark_onnx --model model.onnx --params xgboost_params.h \
 *                        --data /data/local/tmp/raw_data --win 1.0 --repeats 100
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

// ---------------------------------------------------------------------------
// Memory measurement: read VmRSS (resident set size) from /proc/self/status
// ---------------------------------------------------------------------------
static long get_rss_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.compare(0, 6, "VmRSS:") == 0) {
            long val = 0;
            std::sscanf(line.c_str() + 6, "%ld", &val);
            return val;
        }
    }
    return -1;
}

static long get_file_size_bytes(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) == 0) return st.st_size;
    return -1;
}

// ---------------------------------------------------------------------------
// Simple CSV parser: reads first line as header, returns rows as vector of
// string fields.  We keep it dependency-free so it builds easily on AOSP.
// ---------------------------------------------------------------------------
static std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    bool in_quote = false;
    for (char c : line) {
        if (c == '"') {
            in_quote = !in_quote;
        } else if (c == ',' && !in_quote) {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

struct CsvTable {
    std::vector<std::string> header;
    std::vector<std::vector<std::string>> rows;
};

static CsvTable read_csv(const std::string& path) {
    CsvTable table;
    std::ifstream f(path);
    if (!f.is_open()) {
        std::cerr << "Cannot open " << path << std::endl;
        return table;
    }
    std::string line;
    if (std::getline(f, line)) {
        table.header = split_csv_line(line);
    }
    while (std::getline(f, line)) {
        if (!line.empty()) table.rows.push_back(split_csv_line(line));
    }
    return table;
}

static int col_index(const CsvTable& table, const std::string& name) {
    for (size_t i = 0; i < table.header.size(); ++i) {
        if (table.header[i] == name) return static_cast<int>(i);
    }
    return -1;
}

static float parse_float(const std::string& s) {
    try {
        return std::stof(s);
    } catch (...) {
        return 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Feature standardization parameters.  These are normally generated into
// *_params.h; for this harness we read them from a simple JSON file so the same
// binary works for every model without recompilation.
// ---------------------------------------------------------------------------
struct ScalerParams {
    std::vector<std::string> features;
    std::vector<float> mean;
    std::vector<float> scale;
};

static ScalerParams load_scaler_params(const std::string& json_path) {
    ScalerParams sp;
    std::ifstream f(json_path);
    if (!f.is_open()) {
        std::cerr << "Cannot open scaler params " << json_path << std::endl;
        return sp;
    }
    std::string line, all;
    while (std::getline(f, line)) all += line;

    // Minimal JSON extraction: find "features": [...], "mean": [...], "scale": [...]
    auto extract_string_array = [](const std::string& s, const std::string& key) {
        std::vector<std::string> out;
        size_t pos = s.find("\"" + key + "\"");
        if (pos == std::string::npos) return out;
        pos = s.find('[', pos);
        if (pos == std::string::npos) return out;
        size_t end = s.find(']', pos);
        if (end == std::string::npos) return out;
        std::string inner = s.substr(pos + 1, end - pos - 1);
        std::stringstream ss(inner);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            // strip whitespace and quotes
            size_t a = tok.find('"');
            size_t b = tok.rfind('"');
            if (a != std::string::npos && b != std::string::npos && b > a) {
                out.push_back(tok.substr(a + 1, b - a - 1));
            }
        }
        return out;
    };

    auto extract_float_array = [](const std::string& s, const std::string& key) {
        std::vector<float> out;
        size_t pos = s.find("\"" + key + "\"");
        if (pos == std::string::npos) return out;
        pos = s.find('[', pos);
        if (pos == std::string::npos) return out;
        size_t end = s.find(']', pos);
        if (end == std::string::npos) return out;
        std::string inner = s.substr(pos + 1, end - pos - 1);
        std::stringstream ss(inner);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            out.push_back(parse_float(tok));
        }
        return out;
    };

    sp.features = extract_string_array(all, "features");
    sp.mean = extract_float_array(all, "mean");
    sp.scale = extract_float_array(all, "scale");
    return sp;
}

// ---------------------------------------------------------------------------
// Data loading: walk raw_data/0/ and raw_data/1/ and collect windows matching
// the requested window size suffix.
// ---------------------------------------------------------------------------
struct Window {
    std::string user_id;
    int label;
    std::vector<float> raw_features;  // in feature-name order from CSV
};

static std::vector<Window> load_windows(const std::string& base_dir,
                                        float win_size,
                                        const std::vector<std::string>& feature_names) {
    std::vector<Window> windows;
    char suffix[64];
    std::snprintf(suffix, sizeof(suffix), "_win%.1f.csv", win_size);

    for (const char* label_dir : {"0", "1"}) {
        std::string dir = base_dir + "/" + label_dir;
        DIR* d = opendir(dir.c_str());
        if (!d) continue;
        struct dirent* ent;
        while ((ent = readdir(d)) != nullptr) {
            std::string name(ent->d_name);
            if (name.find(suffix) == std::string::npos) continue;
            std::string path = dir + "/" + name;
            CsvTable csv = read_csv(path);
            if (csv.header.empty()) continue;
            int uid_col = col_index(csv, "user_id");
            int label_col = col_index(csv, "label");
            std::vector<int> feat_cols;
            for (const auto& f : feature_names) feat_cols.push_back(col_index(csv, f));
            for (const auto& row : csv.rows) {
                Window w;
                w.user_id = (uid_col >= 0 && uid_col < (int)row.size()) ? row[uid_col] : "unknown";
                w.label = (label_col >= 0 && label_col < (int)row.size()) ? std::atoi(row[label_col].c_str()) : -1;
                for (int c : feat_cols) {
                    w.raw_features.push_back((c >= 0 && c < (int)row.size()) ? parse_float(row[c]) : 0.0f);
                }
                windows.push_back(w);
            }
        }
        closedir(d);
    }
    return windows;
}

// ---------------------------------------------------------------------------
// Standardize a window's raw features using the scaler params.
// ---------------------------------------------------------------------------
static std::vector<float> standardize(const Window& w, const ScalerParams& sp) {
    std::vector<float> out(sp.mean.size(), 0.0f);
    for (size_t i = 0; i < sp.mean.size() && i < w.raw_features.size(); ++i) {
        float scale = sp.scale[i];
        out[i] = scale != 0.0f ? (w.raw_features[i] - sp.mean[i]) / scale : 0.0f;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Statistics helpers.
// ---------------------------------------------------------------------------
static double mean(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
}

static double stddev(const std::vector<double>& v, double m) {
    if (v.size() < 2) return 0.0;
    double s = 0.0;
    for (double x : v) s += (x - m) * (x - m);
    return std::sqrt(s / (v.size() - 1));
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>(p / 100.0 * (v.size() - 1));
    return v[idx];
}

// ---------------------------------------------------------------------------
// Backend abstraction.  We provide two concrete implementations below.
// ---------------------------------------------------------------------------
struct InferenceBackend {
    virtual ~InferenceBackend() = default;
    virtual bool init(const std::string& model_path) = 0;
    virtual float infer(const std::vector<float>& input) = 0;  // returns latency in ms
};

// ---------------------------------------------------------------------------
// ONNX Runtime backend.
// ---------------------------------------------------------------------------
#ifdef USE_ONNX
#include <onnxruntime_cxx_api.h>

struct OnnxBackend : InferenceBackend {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "rp5_benchmark"};
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo memory_info{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
    std::vector<std::string> input_names_str;
    std::vector<std::string> output_names_str;
    std::vector<const char*> input_names;
    std::vector<const char*> output_names;
    std::vector<int64_t> input_shape;
    size_t num_features = 0;

    bool init(const std::string& model_path) override {
        try {
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(1);
            session = std::make_unique<Ort::Session>(env, model_path.c_str(), opts);

            // Auto-detect input and output names from the model
            Ort::AllocatorWithDefaultOptions allocator;
            size_t num_inputs = session->GetInputCount();
            input_names_str.clear();
            input_names.clear();
            for (size_t i = 0; i < num_inputs; ++i) {
                auto name = session->GetInputNameAllocated(i, allocator);
                input_names_str.push_back(name.get());
            }
            for (const auto& n : input_names_str) input_names.push_back(n.c_str());

            size_t num_outputs = session->GetOutputCount();
            output_names_str.clear();
            output_names.clear();
            for (size_t i = 0; i < num_outputs; ++i) {
                auto name = session->GetOutputNameAllocated(i, allocator);
                output_names_str.push_back(name.get());
            }
            for (const auto& n : output_names_str) output_names.push_back(n.c_str());

            std::cout << "  ONNX inputs:  " << num_inputs << " (" << input_names_str[0] << ")\n";
            std::cout << "  ONNX outputs: " << num_outputs << " (" << output_names_str[0] << ")\n";
            return true;
        } catch (const Ort::Exception& e) {
            std::cerr << "ONNX init failed: " << e.what() << std::endl;
            return false;
        }
    }

    float infer(const std::vector<float>& input) override {
        input_shape = {1, (int64_t)input.size()};
        Ort::Value tensor = Ort::Value::CreateTensor<float>(memory_info, const_cast<float*>(input.data()),
                                                            input.size(), input_shape.data(), input_shape.size());
        auto t0 = std::chrono::high_resolution_clock::now();
        auto outputs = session->Run(Ort::RunOptions{nullptr}, input_names.data(), &tensor, 1,
                                    output_names.data(), output_names.size());
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<float, std::milli>(t1 - t0).count();
    }
};
#endif

// ---------------------------------------------------------------------------
// TensorFlow Lite backend (using C API from the AAR).
// ---------------------------------------------------------------------------
#ifdef USE_TFLITE
#include "tensorflow/lite/c/c_api.h"

struct TfliteBackend : InferenceBackend {
    TfLiteModel* model = nullptr;
    TfLiteInterpreterOptions* options = nullptr;
    TfLiteInterpreter* interpreter = nullptr;
    TfLiteTensor* input_tensor = nullptr;
    const TfLiteTensor* output_tensor = nullptr;

    bool init(const std::string& model_path) override {
        model = TfLiteModelCreateFromFile(model_path.c_str());
        if (!model) {
            std::cerr << "TFLite model load failed" << std::endl;
            return false;
        }
        options = TfLiteInterpreterOptionsCreate();
        TfLiteInterpreterOptionsSetNumThreads(options, 1);
        interpreter = TfLiteInterpreterCreate(model, options);
        if (!interpreter) {
            std::cerr << "TFLite interpreter create failed" << std::endl;
            return false;
        }
        if (TfLiteInterpreterAllocateTensors(interpreter) != kTfLiteOk) {
            std::cerr << "TFLite allocate tensors failed" << std::endl;
            return false;
        }
        input_tensor = TfLiteInterpreterGetInputTensor(interpreter, 0);
        output_tensor = TfLiteInterpreterGetOutputTensor(interpreter, 0);

        // Print input dims using C API
        int ndims = TfLiteTensorNumDims(input_tensor);
        std::cout << "  TFLite input dims:  " << ndims << " (";
        for (int i = 0; i < ndims; ++i)
            std::cout << TfLiteTensorDim(input_tensor, i) << (i < ndims - 1 ? "x" : "");
        std::cout << ")\n";
        return true;
    }

    float infer(const std::vector<float>& input) override {
        TfLiteTensorCopyFromBuffer(input_tensor, input.data(), input.size() * sizeof(float));
        auto t0 = std::chrono::high_resolution_clock::now();
        TfLiteInterpreterInvoke(interpreter);
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<float, std::milli>(t1 - t0).count();
    }

    ~TfliteBackend() {
        if (interpreter) TfLiteInterpreterDelete(interpreter);
        if (options) TfLiteInterpreterOptionsDelete(options);
        if (model) TfLiteModelDelete(model);
    }
};
#endif

// ---------------------------------------------------------------------------
// Main benchmark driver.
// ---------------------------------------------------------------------------
static void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " --model <path> --params <scaler.json> --data <raw_data_dir> "
              << "--win <window_size> --backend <onnx|tflite> [--repeats N] [--warmup N]\n";
}

int main(int argc, char** argv) {
    std::string model_path, params_path, data_dir, backend_str;
    float win_size = 1.0f;
    int repeats = 100;
    int warmup = 10;

    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--params" && i + 1 < argc) params_path = argv[++i];
        else if (arg == "--data" && i + 1 < argc) data_dir = argv[++i];
        else if (arg == "--win" && i + 1 < argc) win_size = std::stof(argv[++i]);
        else if (arg == "--backend" && i + 1 < argc) backend_str = argv[++i];
        else if (arg == "--repeats" && i + 1 < argc) repeats = std::atoi(argv[++i]);
        else if (arg == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty() || params_path.empty() || data_dir.empty() || backend_str.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    ScalerParams sp = load_scaler_params(params_path);
    if (sp.features.empty()) {
        std::cerr << "Failed to load scaler params" << std::endl;
        return 1;
    }
    std::cout << "Model: " << model_path << "\n";
    std::cout << "Features: " << sp.features.size() << "\n";
    std::cout << "Window size: " << win_size << " s\n";

    std::vector<Window> windows = load_windows(data_dir, win_size, sp.features);
    if (windows.empty()) {
        std::cerr << "No windows found in " << data_dir << " for win " << win_size << std::endl;
        return 1;
    }
    std::cout << "Loaded windows: " << windows.size() << "\n";

    std::unique_ptr<InferenceBackend> backend;
#ifdef USE_ONNX
    if (backend_str == "onnx") backend = std::make_unique<OnnxBackend>();
#endif
#ifdef USE_TFLITE
    if (backend_str == "tflite") backend = std::make_unique<TfliteBackend>();
#endif
    if (!backend) {
        std::cerr << "Backend '" << backend_str << "' not compiled in. "
                  << "Build with -DUSE_ONNX or -DUSE_TFLITE." << std::endl;
        return 1;
    }

    if (!backend->init(model_path)) return 1;

    // Warmup
    std::vector<float> sample = standardize(windows[0], sp);
    for (int i = 0; i < warmup; ++i) backend->infer(sample);

    // Per-window inference timing
    std::vector<double> latencies;
    latencies.reserve(windows.size() * repeats);
    for (int r = 0; r < repeats; ++r) {
        for (const auto& w : windows) {
            std::vector<float> x = standardize(w, sp);
            latencies.push_back(backend->infer(x));
        }
    }

    double m = mean(latencies);
    double s = stddev(latencies, m);
    double p50 = percentile(latencies, 50.0);
    double p95 = percentile(latencies, 95.0);
    double p99 = percentile(latencies, 99.0);
    double total_ms = std::accumulate(latencies.begin(), latencies.end(), 0.0);

    std::cout << "\n=== Per-window latency ===\n";
    std::cout << "Repeats per window: " << repeats << "\n";
    std::cout << "Total inferences:   " << latencies.size() << "\n";
    std::cout << "Mean:   " << m << " ms\n";
    std::cout << "Std:    " << s << " ms\n";
    std::cout << "P50:    " << p50 << " ms\n";
    std::cout << "P95:    " << p95 << " ms\n";
    std::cout << "P99:    " << p99 << " ms\n";
    std::cout << "Total:  " << total_ms << " ms\n";

    // Disk size of model file
    long model_bytes = get_file_size_bytes(model_path);
    double model_kb = model_bytes > 0 ? model_bytes / 1024.0 : 0.0;
    std::cout << "\n=== Model size ===\n";
    std::cout << "Model file: " << model_kb << " KB (" << model_bytes << " bytes)\n";

    // Peak RSS during inference
    long rss_after = get_rss_kb();
    std::cout << "\n=== Memory ===\n";
    std::cout << "RSS after inference: " << rss_after << " KB (" << rss_after / 1024.0 << " MB)\n";

    // Per-subject aggregation: time one inference per subject (first window)
    std::map<std::string, Window> first_by_user;
    for (const auto& w : windows) first_by_user[w.user_id] = w;
    std::vector<double> subject_latencies;
    subject_latencies.reserve(first_by_user.size());
    for (const auto& kv : first_by_user) {
        std::vector<float> x = standardize(kv.second, sp);
        subject_latencies.push_back(backend->infer(x));
    }
    double sm = mean(subject_latencies);
    double ss = stddev(subject_latencies, sm);
    std::cout << "\n=== Per-subject latency (" << subject_latencies.size() << " subjects) ===\n";
    std::cout << "Mean: " << sm << " ms\n";
    std::cout << "Std:  " << ss << " ms\n";

    return 0;
}
