#!/usr/bin/env python3
"""Profile ML models: latency, disk size, and peak memory usage.

Reads unified_pipeline_results.csv, picks the best final row per model, rebuilds
each model with its best hyperparameters, and measures:
- Inference latency (ms per window, from CSV or remeasured)
- Serialized model disk size (pickled)
- Peak training memory (via tracemalloc)

Outputs:
    - model_profile.csv
    - model_profile.png
    - model_profile.pdf
"""

import argparse
import glob
import os
import pickle
import time
import tracemalloc

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tensorflow.keras.layers import (Conv1D, Dense, Dropout, Flatten, Input,
                                     GlobalAveragePooling1D, LayerNormalization,
                                     MultiHeadAttention)
from tensorflow.keras.models import Model, Sequential
from xgboost import XGBClassifier

RANDOM_STATE = 84
TEST_SIZE = 0.2

TUNING_GRIDS = {
    "RandomForest": {
        "model": RandomForestClassifier,
        "fixed": {"class_weight": "balanced", "random_state": RANDOM_STATE, "n_jobs": -1},
    },
    "XGBoost": {
        "model": XGBClassifier,
        "fixed": {"random_state": RANDOM_STATE, "eval_metric": "logloss", "tree_method": "hist", "n_jobs": -1},
    },
    "SVM-RBF": {
        "model": SVC,
        "fixed": {"kernel": "rbf", "probability": True, "class_weight": "balanced", "random_state": RANDOM_STATE},
    },
    "MLP": {
        "model": MLPClassifier,
        "fixed": {"max_iter": 1000, "random_state": RANDOM_STATE},
    },
}


def build_cnn(input_dim):
    model = Sequential([
        Input(shape=(input_dim, 1)),
        Conv1D(32, min(2, input_dim), activation="relu"),
        Flatten(),
        Dense(16, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_transformer(input_dim):
    inputs = Input(shape=(input_dim, 1))
    attn = MultiHeadAttention(num_heads=2, key_dim=input_dim)(inputs, inputs)
    attn = Dropout(0.1)(attn)
    res = LayerNormalization(epsilon=1e-6)(attn + inputs)
    x = GlobalAveragePooling1D()(res)
    x = Dense(16, activation="relu")(x)
    outputs = Dense(1, activation="sigmoid")(x)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def load_sweep_data(base_dir, win_size):
    suffix = f"_win{win_size}.csv"
    combined = []
    for label in ["0", "1"]:
        folder = os.path.join(base_dir, label)
        if not os.path.exists(folder):
            continue
        paths = glob.glob(os.path.join(folder, f"*{suffix}"))
        for p in paths:
            try:
                df = pd.read_csv(p)
                if not df.empty:
                    combined.append(df)
            except Exception:
                continue
    if not combined:
        return pd.DataFrame()
    return pd.concat(combined, axis=0, ignore_index=True).dropna().drop_duplicates()


def measure_latency(clf, X_test_s, n_repeats=100):
    """Measure average inference latency in ms per sample."""
    # Warmup
    clf.predict(X_test_s[:1])
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        clf.predict(X_test_s)
        times.append((time.perf_counter() - t0) / len(X_test_s) * 1000)
    return float(np.mean(times))


def measure_disk_size(clf):
    """Return serialized model size in KB."""
    buf = pickle.dumps(clf)
    return len(buf) / 1024.0


def measure_memory_sklearn(clf_class, fixed, params, X_train_s, y_train):
    """Measure peak memory during sklearn training in MB."""
    tracemalloc.start()
    clf = clf_class(**{**fixed, **params})
    clf.fit(X_train_s, y_train)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / (1024 * 1024)


def profile_keras_model(builder, X_train_s, y_train, X_test_s, n_repeats=20):
    """Profile a Keras model: latency (ms/sample), disk size (KB), memory (MB)."""
    input_dim = X_train_s.shape[1]
    X_tr = X_train_s.reshape(-1, input_dim, 1)
    X_te = X_test_s.reshape(-1, input_dim, 1)

    tracemalloc.start()
    model = builder(input_dim)
    model.fit(X_tr, y_train, epochs=15, batch_size=32, verbose=0)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    memory_mb = peak / (1024 * 1024)

    # Warmup
    model.predict(X_te[:1], verbose=0)
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        model.predict(X_te, verbose=0)
        times.append((time.perf_counter() - t0) / len(X_te) * 1000)
    latency_ms = float(np.mean(times))

    # Save to temp file to measure disk size
    tmp_path = "/tmp/profile_keras_model.keras"
    model.save(tmp_path)
    disk_kb = os.path.getsize(tmp_path) / 1024.0
    os.remove(tmp_path)

    return latency_ms, disk_kb, memory_mb


def profile_models(csv_path, base_dir, output_stem):
    df = pd.read_csv(csv_path)
    # Use final tuned rows only
    if "is_ranking_sweep" in df.columns:
        df = df[(df["is_ranking_sweep"] == False) | (df["is_ranking_sweep"].isna())]

    # Best row per model by subject_f1
    best_rows = df.loc[df.groupby("model")["subject_f1"].idxmax()]

    records = []
    for _, row in best_rows.iterrows():
        model_name = row["model"]
        win_size = row["window_size"]
        features = [f.strip() for f in row["selected_features"].split(",")]

        df_all = load_sweep_data(base_dir, win_size)
        if df_all.empty:
            continue

        gss = GroupShuffleSplit(n_splits=1, train_size=(1 - TEST_SIZE), random_state=RANDOM_STATE)
        train_idx, test_idx = next(gss.split(df_all, df_all["label"], groups=df_all["user_id"]))
        train_df = df_all.iloc[train_idx]
        test_df = df_all.iloc[test_idx]

        X_train = train_df[features]
        y_train = train_df["label"]
        X_test = test_df[features]
        y_test = test_df["label"]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        if model_name in TUNING_GRIDS:
            cfg = TUNING_GRIDS[model_name]
            params = eval(row["best_params"]) if row["best_params"] != "fixed_architecture" else {}
            clf = cfg["model"](**{**cfg["fixed"], **params})
            latency_ms = measure_latency(clf.fit(X_train_s, y_train), X_test_s)
            disk_kb = measure_disk_size(clf)
            memory_mb = measure_memory_sklearn(cfg["model"], cfg["fixed"], params, X_train_s, y_train)
        elif model_name == "CNN":
            latency_ms, disk_kb, memory_mb = profile_keras_model(
                build_cnn, X_train_s, y_train, X_test_s
            )
        elif model_name == "Transformer":
            latency_ms, disk_kb, memory_mb = profile_keras_model(
                build_transformer, X_train_s, y_train, X_test_s
            )
        else:
            continue

        records.append({
            "model": model_name,
            "window_size": win_size,
            "k": row["k"],
            "subject_f1": row["subject_f1"],
            "latency_ms": latency_ms,
            "disk_kb": disk_kb,
            "memory_mb": memory_mb,
        })
        print(f"{model_name}: latency={latency_ms:.4f} ms, disk={disk_kb:.1f} KB, memory={memory_mb:.1f} MB")

    profile_df = pd.DataFrame(records)
    profile_df.to_csv(f"{output_stem}.csv", index=False)
    plot_profile(profile_df, output_stem)
    return profile_df


def plot_profile(profile_df, output_stem):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    metrics = [
        ("latency_ms", "Inference Latency (ms/window)"),
        ("disk_kb", "Model Disk Size (KB)"),
        ("memory_mb", "Peak Training Memory (MB)"),
    ]
    colors = plt.cm.tab10(np.linspace(0, 1, len(profile_df)))

    for ax, (col, title) in zip(axes, metrics):
        bars = ax.bar(profile_df["model"], profile_df[col], color=colors, edgecolor="black")
        ax.set_ylabel(title, fontsize=14)
        ax.set_xlabel("Model", fontsize=14)
        ax.set_title(title, fontsize=16)
        ax.tick_params(axis="x", rotation=30, labelsize=12)
        ax.tick_params(axis="y", labelsize=12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=10,
            )

    plt.tight_layout()
    plt.savefig(f"{output_stem}.png", dpi=300)
    plt.savefig(f"{output_stem}.pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved {output_stem}.png and {output_stem}.pdf")


def main():
    parser = argparse.ArgumentParser(description="Profile ML models from unified pipeline results.")
    parser.add_argument("--csv", default="unified_pipeline_results.csv", help="Results CSV")
    parser.add_argument("--base_dir", default="data", help="Raw data folder")
    parser.add_argument("--output", default="model_profile", help="Output file stem")
    args = parser.parse_args()

    profile_models(args.csv, args.base_dir, args.output)


if __name__ == "__main__":
    main()
