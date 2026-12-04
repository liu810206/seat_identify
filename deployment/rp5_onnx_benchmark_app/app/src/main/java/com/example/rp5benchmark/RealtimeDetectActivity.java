package com.example.rp5benchmark;

import android.app.Activity;
import android.content.Context;
import android.graphics.Color;
import android.os.Bundle;
import android.util.DisplayMetrics;
import android.view.MotionEvent;
import android.view.View;
import android.view.WindowManager;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.List;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

/**
 * Real-time touch-based driver/passenger detection on RP5.
 *
 * Collects touch strokes within a sliding 1-second window, extracts the 15
 * features used by the RandomForest model, runs ONNX inference, and displays
 * a red overlay (driver) or blue overlay (passenger).
 *
 * The model file and scaler_params.json must be at:
 *   /sdcard/aosp_export_5sec_randomforest/model.onnx
 *   /sdcard/aosp_export_5sec_randomforest/scaler_params.json
 */
public class RealtimeDetectActivity extends Activity {

    private static final String TAG = "RealtimeDetect";
    private static final String MODEL_DIR = "/sdcard/aosp_export_5sec_randomforest";
    private static final float WINDOW_SECONDS = 1.0f;
    private static final float MM_PER_INCH = 25.4f;

    // Screen dimensions in mm
    private float screenWidthMm;
    private float screenHeightMm;

    // ONNX Runtime
    private OrtEnvironment env;
    private OrtSession session;
    private String inputName;

    // Scaler params
    private float[] scalerMean;
    private float[] scalerScale;
    private final String[] FEATURE_NAMES = {
        "tap_regularity", "duty_cycle", "latency_volatility", "mean_x_mm",
        "burstiness_score", "click_duration_s", "start_y_mm", "start_x_mm",
        "end_x_mm", "end_y_mm", "click_latency_s", "mean_y_mm",
        "e2e_intercept_mm", "max_deviation_mm", "avg_vel_mm_s"
    };

    // Touch data collection
    private final List<Stroke> strokes = new ArrayList<>();
    private Stroke currentStroke = null;
    private long windowStartTime = 0;

    // UI
    private View overlayView;
    private TextView statusText;
    private int currentColor = Color.TRANSPARENT;

    // Stroke data: a single touch from ACTION_DOWN to ACTION_UP
    private static class Stroke {
        float startX, startY;
        float endX, endY;
        float sumX, sumY;
        int pointCount;
        long startTime, endTime;
        final List<float[]> points = new ArrayList<>();  // x_mm, y_mm, timestamp_s
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        // Compute screen size in mm
        DisplayMetrics dm = new DisplayMetrics();
        WindowManager wm = (WindowManager) getSystemService(Context.WINDOW_SERVICE);
        wm.getDefaultDisplay().getRealMetrics(dm);
        float xdpi = dm.xdpi > 0 ? dm.xdpi : dm.densityDpi;
        float ydpi = dm.ydpi > 0 ? dm.ydpi : dm.densityDpi;
        screenWidthMm = dm.widthPixels / xdpi * MM_PER_INCH;
        screenHeightMm = dm.heightPixels / ydpi * MM_PER_INCH;

        // Load model and scaler
        try {
            loadModel();
            loadScalerParams();
        } catch (Exception e) {
            Toast.makeText(this, "Failed to load model: " + e.getMessage(), Toast.LENGTH_LONG).show();
            finish();
            return;
        }

        // Full-screen overlay layout
        overlayView = new View(this) {
            @Override
            public boolean onTouchEvent(MotionEvent event) {
                return handleTouchEvent(event);
            }
        };
        overlayView.setBackgroundColor(Color.TRANSPARENT);

        statusText = new TextView(this);
        statusText.setText("Touch the screen to detect driver/passenger...");
        statusText.setPadding(20, 20, 20, 20);
        statusText.setTextColor(Color.WHITE);
        statusText.setTextSize(16);

        // Use a FrameLayout-like approach: overlay fills screen, status on top
        android.widget.FrameLayout layout = new android.widget.FrameLayout(this);
        layout.addView(overlayView, new android.widget.FrameLayout.LayoutParams(
                android.widget.FrameLayout.LayoutParams.MATCH_PARENT,
                android.widget.FrameLayout.LayoutParams.MATCH_PARENT));
        layout.addView(statusText, new android.widget.FrameLayout.LayoutParams(
                android.widget.FrameLayout.LayoutParams.WRAP_CONTENT,
                android.widget.FrameLayout.LayoutParams.WRAP_CONTENT));

        setContentView(layout);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }

    private void loadModel() throws Exception {
        File modelFile = new File(MODEL_DIR, "model.onnx");
        if (!modelFile.exists()) {
            throw new IOException("Model not found: " + modelFile.getAbsolutePath());
        }
        env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(1);
        session = env.createSession(modelFile.getAbsolutePath(), opts);
        inputName = session.getInputs().get(0).getName();
    }

    private void loadScalerParams() throws IOException {
        File f = new File(MODEL_DIR, "scaler_params.json");
        StringBuilder json = new StringBuilder();
        try (java.io.BufferedReader br = new java.io.BufferedReader(new java.io.FileReader(f))) {
            String line;
            while ((line = br.readLine()) != null) json.append(line);
        }
        String s = json.toString();
        scalerMean = extractFloatArray(s, "mean");
        scalerScale = extractFloatArray(s, "scale");
    }

    private float[] extractFloatArray(String s, String key) {
        int i = s.indexOf("\"" + key + "\"");
        int a = s.indexOf('[', i);
        int b = s.indexOf(']', a);
        String inner = s.substring(a + 1, b);
        String[] toks = inner.split(",");
        float[] out = new float[toks.length];
        for (int j = 0; j < toks.length; j++) out[j] = Float.parseFloat(toks[j].trim());
        return out;
    }

    private float pxToMmX(float px) {
        return px / getWidth() * screenWidthMm;
    }

    private float pxToMmY(float py) {
        return py / getHeight() * screenHeightMm;
    }

    private boolean handleTouchEvent(MotionEvent event) {
        float xMm = pxToMmX(event.getX());
        float yMm = pxToMmY(event.getY());
        long now = event.getEventTime();

        switch (event.getActionMasked()) {
            case MotionEvent.ACTION_DOWN:
                if (windowStartTime == 0) windowStartTime = now;
                currentStroke = new Stroke();
                currentStroke.startX = xMm;
                currentStroke.startY = yMm;
                currentStroke.endX = xMm;
                currentStroke.endY = yMm;
                currentStroke.sumX = xMm;
                currentStroke.sumY = yMm;
                currentStroke.pointCount = 1;
                currentStroke.startTime = now;
                currentStroke.endTime = now;
                currentStroke.points.add(new float[]{xMm, yMm, (now - windowStartTime) / 1000.0f});
                break;

            case MotionEvent.ACTION_MOVE:
                if (currentStroke != null) {
                    currentStroke.endX = xMm;
                    currentStroke.endY = yMm;
                    currentStroke.sumX += xMm;
                    currentStroke.sumY += yMm;
                    currentStroke.pointCount++;
                    currentStroke.endTime = now;
                    currentStroke.points.add(new float[]{xMm, yMm, (now - windowStartTime) / 1000.0f});
                }
                break;

            case MotionEvent.ACTION_UP:
                if (currentStroke != null) {
                    currentStroke.endX = xMm;
                    currentStroke.endY = yMm;
                    currentStroke.endTime = now;
                    strokes.add(currentStroke);
                    currentStroke = null;
                }
                break;
        }

        // Check if window has elapsed
        if (now - windowStartTime >= WINDOW_SECONDS * 1000) {
            if (!strokes.isEmpty()) {
                runInference();
            }
            // Reset window
            strokes.clear();
            windowStartTime = now;
        }

        return true;
    }

    private void runInference() {
        try {
            float[] features = extractFeatures();
            float[] standardized = new float[features.length];
            for (int i = 0; i < features.length; i++) {
                standardized[i] = scalerScale[i] != 0
                        ? (features[i] - scalerMean[i]) / scalerScale[i] : 0f;
            }

            long[] shape = {1, standardized.length};
            OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(standardized), shape);
            OrtSession.Result result = session.run(java.util.Collections.singletonMap(inputName, tensor));
            tensor.close();

            // Get predicted label (first output)
            long[] label = (long[]) result.get(0).getValue();
            result.close();

            int prediction = (int) label[0];
            updateOverlay(prediction);

        } catch (Exception e) {
            runOnUiThread(() -> statusText.setText("Inference error: " + e.getMessage()));
        }
    }

    private float[] extractFeatures() {
        int n = strokes.size();
        float[] f = new float[15];

        // start_x_mm, start_y_mm (first stroke start)
        f[6] = strokes.get(0).startX;  // start_y_mm
        f[7] = strokes.get(0).startX;  // start_x_mm  (will fix below)

        // Fix: map correctly
        f[7] = strokes.get(0).startX;  // start_x_mm
        f[6] = strokes.get(0).startY;  // start_y_mm

        // end_x_mm, end_y_mm (last stroke end)
        Stroke last = strokes.get(n - 1);
        f[8] = last.endX;   // end_x_mm
        f[9] = last.endY;   // end_y_mm

        // mean_x_mm, mean_y_mm (across all stroke points)
        float totalX = 0, totalY = 0;
        int totalPoints = 0;
        for (Stroke s : strokes) {
            totalX += s.sumX;
            totalY += s.sumY;
            totalPoints += s.pointCount;
        }
        f[3] = totalX / totalPoints;  // mean_x_mm
        f[11] = totalY / totalPoints; // mean_y_mm

        // click_duration_s (total touch time)
        float totalDuration = 0;
        for (Stroke s : strokes) {
            totalDuration += (s.endTime - s.startTime) / 1000.0f;
        }
        f[5] = totalDuration;  // click_duration_s

        // click_latency_s (average gap between strokes)
        float totalLatency = 0;
        for (int i = 1; i < n; i++) {
            totalLatency += (strokes.get(i).startTime - strokes.get(i - 1).endTime) / 1000.0f;
        }
        f[10] = n > 1 ? totalLatency / (n - 1) : 0f;  // click_latency_s

        // duty_cycle (touch time / window time)
        f[1] = totalDuration / WINDOW_SECONDS;  // duty_cycle

        // tap_regularity (number of strokes / window time)
        f[0] = n / WINDOW_SECONDS;  // tap_regularity

        // latency_volatility (std of inter-stroke latencies)
        if (n > 2) {
            float[] lats = new float[n - 1];
            float latMean = 0;
            for (int i = 1; i < n; i++) {
                lats[i - 1] = (strokes.get(i).startTime - strokes.get(i - 1).endTime) / 1000.0f;
                latMean += lats[i - 1];
            }
            latMean /= (n - 1);
            float latVar = 0;
            for (float l : lats) latVar += (l - latMean) * (l - latMean);
            f[2] = (float) Math.sqrt(latVar / (n - 1));  // latency_volatility
        } else {
            f[2] = 0f;
        }

        // burstiness_score (coefficient of variation of inter-stroke intervals)
        if (n > 2 && f[2] > 0) {
            float latMean = totalLatency / (n - 1);
            f[4] = latMean > 0 ? (f[2] - latMean) / (f[2] + latMean) : 0f;  // burstiness_score
        } else {
            f[4] = 0f;
        }

        // e2e_intercept_mm (Euclidean distance from first start to last end)
        float dx = last.endX - strokes.get(0).startX;
        float dy = last.endY - strokes.get(0).startY;
        f[12] = (float) Math.sqrt(dx * dx + dy * dy);  // e2e_intercept_mm

        // max_deviation_mm (max perpendicular deviation from start-end line)
        float maxDev = 0;
        float lineLen = (float) Math.sqrt(dx * dx + dy * dy);
        if (lineLen > 0) {
            for (Stroke s : strokes) {
                for (float[] pt : s.points) {
                    float px = pt[0] - strokes.get(0).startX;
                    float py = pt[1] - strokes.get(0).startY;
                    float dev = Math.abs(px * dy - py * dx) / lineLen;
                    if (dev > maxDev) maxDev = dev;
                }
            }
        }
        f[13] = maxDev;  // max_deviation_mm

        // avg_vel_mm_s (average velocity across all points)
        float totalVel = 0;
        int velCount = 0;
        for (Stroke s : strokes) {
            for (int i = 1; i < s.points.size(); i++) {
                float[] p0 = s.points.get(i - 1);
                float[] p1 = s.points.get(i);
                float dist = (float) Math.sqrt(
                        (p1[0] - p0[0]) * (p1[0] - p0[0]) +
                        (p1[1] - p0[1]) * (p1[1] - p0[1]));
                float dt = p1[2] - p0[2];
                if (dt > 0) {
                    totalVel += dist / dt;
                    velCount++;
                }
            }
        }
        f[14] = velCount > 0 ? totalVel / velCount : 0f;  // avg_vel_mm_s

        return f;
    }

    private void updateOverlay(int prediction) {
        runOnUiThread(() -> {
            if (prediction == 0) {
                // Driver — red overlay
                currentColor = Color.argb(80, 255, 0, 0);
                statusText.setText("DRIVER detected (red overlay)");
            } else {
                // Passenger — blue overlay
                currentColor = Color.argb(80, 0, 0, 255);
                statusText.setText("PASSENGER detected (blue overlay)");
            }
            overlayView.setBackgroundColor(currentColor);
        });
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (session != null) session.close();
    }
}