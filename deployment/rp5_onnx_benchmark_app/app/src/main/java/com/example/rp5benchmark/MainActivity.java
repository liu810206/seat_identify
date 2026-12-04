package com.example.rp5benchmark;

import android.Manifest;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.os.Environment;
import android.widget.Button;
import android.widget.TextView;
import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

public class MainActivity extends AppCompatActivity {

    private static final int REQUEST_CODE = 100;
    private TextView resultText;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        resultText = findViewById(R.id.resultText);
        Button runButton = findViewById(R.id.runButton);
        runButton.setOnClickListener(v -> checkPermissionAndRun());

        Button realtimeButton = new Button(this);
        realtimeButton.setText("Launch Real-time Detection");
        realtimeButton.setOnClickListener(v -> {
            startActivity(new Intent(this, RealtimeDetectActivity.class));
        });
        android.widget.LinearLayout layout = (android.widget.LinearLayout) findViewById(R.id.runButton).getParent();
        layout.addView(realtimeButton, 1);
    }

    private void checkPermissionAndRun() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.READ_EXTERNAL_STORAGE)
                != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this,
                    new String[]{Manifest.permission.READ_EXTERNAL_STORAGE}, REQUEST_CODE);
        } else {
            runBenchmark();
        }
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, @NonNull String[] permissions,
                                           @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQUEST_CODE && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            runBenchmark();
        }
    }

    private void runBenchmark() {
        new Thread(() -> {
            StringBuilder sb = new StringBuilder();
            File baseDir = new File(Environment.getExternalStorageDirectory(), "raw_data");
                baseDir = new File("/data/local/tmp/raw_data");
            }

            String[] models = {"xgboost", "randomforest", "svm_rbf", "mlp"};
            for (String tag : models) {
                sb.append("
=== ").append(tag.toUpperCase()).append(" ===
");
                try {
                    sb.append(benchmarkModel(tag, baseDir));
                } catch (Exception e) {
                    sb.append("Error: ").append(e.getMessage()).append("
");
                }
            }
            runOnUiThread(() -> resultText.setText(sb.toString()));
        }).start();
    }

    private String benchmarkModel(String tag, File baseDir) throws Exception {
        StringBuilder out = new StringBuilder();
        File modelDir = new File("/data/local/tmp/aosp_export_5sec_" + tag);
        File modelFile = new File(modelDir, "model.onnx");
        File scalerFile = new File(modelDir, "scaler_params.json");

        ScalerParams sp = loadScalerParams(scalerFile);
        float winSize = tag.equals("mlp") ? 2.0f : 1.0f;
        List<Window> windows = loadWindows(baseDir, winSize, sp.features);
        if (windows.isEmpty()) {
            return "No windows found
";
        }

        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(1);
        OrtSession session = env.createSession(modelFile.getAbsolutePath(), opts);

        // Warmup
        float[] sample = standardize(windows.get(0), sp);
        OnnxTensor tensor = OnnxTensor.createTensor(env, new float[][]{sample});
        session.run(Collections.singletonMap("input", tensor));
        tensor.close();

        int repeats = 100;
        List<Double> latencies = new ArrayList<>();
        for (int r = 0; r < repeats; r++) {
            for (Window w : windows) {
                float[] x = standardize(w, sp);
                long t0 = System.nanoTime();
                OnnxTensor t = OnnxTensor.createTensor(env, new float[][]{x});
                session.run(Collections.singletonMap("input", t));
                t.close();
                long t1 = System.nanoTime();
                latencies.add((t1 - t0) / 1_000_000.0);
            }
        }

        out.append("Features: ").append(sp.features.length).append("
");
        out.append("Windows: ").append(windows.size()).append("
");
        out.append("Inferences: ").append(latencies.size()).append("
");
        out.append("Mean: ").append(String.format(Locale.US, "%.3f", mean(latencies))).append(" ms
");
        out.append("P50: ").append(String.format(Locale.US, "%.3f", percentile(latencies, 50))).append(" ms
");
        out.append("P95: ").append(String.format(Locale.US, "%.3f", percentile(latencies, 95))).append(" ms
");
        out.append("P99: ").append(String.format(Locale.US, "%.3f", percentile(latencies, 99))).append(" ms
");

        session.close();
        opts.close();
        return out.toString();
    }

    private ScalerParams loadScalerParams(File f) throws IOException {
        StringBuilder json = new StringBuilder();
        try (BufferedReader br = new BufferedReader(new FileReader(f))) {
            String line;
            while ((line = br.readLine()) != null) json.append(line);
        }
        String s = json.toString();
        String[] features = extractStringArray(s, "features");
        float[] mean = extractFloatArray(s, "mean");
        float[] scale = extractFloatArray(s, "scale");
        return new ScalerParams(features, mean, scale);
    }

    private String[] extractStringArray(String s, String key) {
        int i = s.indexOf(""" + key + """);
        int a = s.indexOf('[', i);
        int b = s.indexOf(']', a);
        String inner = s.substring(a + 1, b);
        List<String> out = new ArrayList<>();
        for (String tok : inner.split(",")) {
            tok = tok.trim();
            int q1 = tok.indexOf('"');
            int q2 = tok.lastIndexOf('"');
            if (q1 >= 0 && q2 > q1) out.add(tok.substring(q1 + 1, q2));
        }
        return out.toArray(new String[0]);
    }

    private float[] extractFloatArray(String s, String key) {
        int i = s.indexOf(""" + key + """);
        int a = s.indexOf('[', i);
        int b = s.indexOf(']', a);
        String inner = s.substring(a + 1, b);
        String[] toks = inner.split(",");
        float[] out = new float[toks.length];
        for (int j = 0; j < toks.length; j++) out[j] = Float.parseFloat(toks[j].trim());
        return out;
    }

    private List<Window> loadWindows(File baseDir, float winSize, String[] features) throws IOException {
        List<Window> list = new ArrayList<>();
        String suffix = String.format(Locale.US, "_win%.1f.csv", winSize);
        for (String labelDir : new String[]{"0", "1"}) {
            File dir = new File(baseDir, labelDir);
            File[] files = dir.listFiles();
            if (files == null) continue;
            for (File f : files) {
                CsvTable csv = readCsv(f);
                int uidCol = colIndex(csv, "user_id");
                int labelCol = colIndex(csv, "label");
                int[] featCols = new int[features.length];
                for (int i = 0; i < features.length; i++) featCols[i] = colIndex(csv, features[i]);
                for (String[] row : csv.rows) {
                    Window w = new Window();
                    w.userId = uidCol >= 0 ? row[uidCol] : "unknown";
                    w.label = labelCol >= 0 ? Integer.parseInt(row[labelCol]) : -1;
                    w.raw = new float[features.length];
                    for (int i = 0; i < features.length; i++) {
                        w.raw[i] = featCols[i] >= 0 ? Float.parseFloat(row[featCols[i]]) : 0f;
                    }
                    list.add(w);
                }
            }
        }
        return list;
    }

    private CsvTable readCsv(File f) throws IOException {
        CsvTable t = new CsvTable();
        try (BufferedReader br = new BufferedReader(new FileReader(f))) {
            String line = br.readLine();
            if (line != null) t.header = splitLine(line);
            while ((line = br.readLine()) != null) {
            }
        }
        return t;
    }

    private String[] splitLine(String line) {
        List<String> out = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        boolean inQuote = false;
        for (char c : line.toCharArray()) {
            else cur.append(c);
        }
        out.add(cur.toString());
        return out.toArray(new String[0]);
    }

    private int colIndex(CsvTable t, String name) {
        for (int i = 0; i < t.header.length; i++) if (t.header[i].equals(name)) return i;
        return -1;
    }

    private float[] standardize(Window w, ScalerParams sp) {
        float[] out = new float[sp.mean.length];
        for (int i = 0; i < sp.mean.length; i++) {
            out[i] = sp.scale[i] != 0 ? (w.raw[i] - sp.mean[i]) / sp.scale[i] : 0f;
        }
        return out;
    }

    private double mean(List<Double> v) {
        double s = 0;
        for (double x : v) s += x;
        return s / v.size();
    }

    private double percentile(List<Double> v, double p) {
        List<Double> sorted = new ArrayList<>(v);
        Collections.sort(sorted);
        int idx = (int) (p / 100.0 * (sorted.size() - 1));
        return sorted.get(idx);
    }

    static class ScalerParams {
        String[] features;
        float[] mean;
        float[] scale;
        ScalerParams(String[] f, float[] m, float[] s) { features = f; mean = m; scale = s; }
    }

    static class Window {
        String userId;
        int label;
        float[] raw;
    }

    static class CsvTable {
        String[] header = new String[0];
        List<String[]> rows = new ArrayList<>();
    }
}
