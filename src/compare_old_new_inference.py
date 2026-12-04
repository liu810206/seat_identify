#!/usr/bin/env python3
"""Compare model performance on old-format vs new-format data.

Uses the best configuration found by unified_pipeline.py for each model,
trains on the combined data, and reports window-level and subject-level
metrics separately for old-format files (no MMDD_ prefix) and new-format
files (MMDD_ prefix).
"""

import argparse
import glob
import os
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tensorflow.keras.layers import (
    Conv1D,
    Dense,
    Dropout,
    Flatten,
    GlobalAveragePooling1D,
    Input,
    LayerNormalization,
    MaxPooling1D,
    MultiHeadAttention,
)
from tensorflow.keras.models import Model
from xgboost import XGBClassifier

# Must match unified_pipeline.py
TEST_SIZE = 0.2
RANDOM_STATE = 84

TUNING_GRIDS = {
    "RandomForest": {
        "model": RandomForestClassifier,
        "fixed": {
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        },
    },
    "XGBoost": {
        "model": XGBClassifier,
        "fixed": {
            "random_state": RANDOM_STATE,
            "eval_metric": "logloss",
            "tree_method": "hist",
            "n_jobs": -1,
        },
    },
    "SVM-RBF": {
        "model": SVC,
        "fixed": {
            "kernel": "rbf",
            "probability": True,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
        },
    },
    "MLP": {
        "model": MLPClassifier,
        "fixed": {"max_iter": 1000, "random_state": RANDOM_STATE},
    },
}


def build_cnn(input_shape):
    inputs = Input(shape=input_shape)
    x = Conv1D(32, 3, activation="relu", padding="same")(inputs)
    x = MaxPooling1D(2)(x)
    x = Conv1D(64, 3, activation="relu", padding="same")(x)
    x = MaxPooling1D(2)(x)
    x = Flatten()(x)
    x = Dense(32, activation="relu")(x)
    outputs = Dense(1, activation="sigmoid")(x)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_transformer(input_shape):
    inputs = Input(shape=input_shape)
    attn = MultiHeadAttention(num_heads=2, key_dim=input_shape[0])(inputs, inputs)
    attn = Dropout(0.1)(attn)
    res = LayerNormalization(epsilon=1e-6)(attn + inputs)
    x = GlobalAveragePooling1D()(res)
    x = Dense(16, activation="relu")(x)
    outputs = Dense(1, activation="sigmoid")(x)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def _screen_map(base_dir):
    root = Path(base_dir).resolve().parent
    p = root / "config" / "sessions.csv"
    if not p.exists():
        return None
    t = pd.read_csv(p)
    return dict(zip(t["session_id"], t["screen"].map({"old_hmtech": "old",
                                                      "new_elecrow": "new"})))


def load_windowed_data(base_dir: str, win_size: float, old_regex: str, new_regex: str):
    """Load windowed CSVs and tag each row as old or new format."""
    suffix = f"_win{win_size}.csv"
    fmap = _screen_map(base_dir)
    frames = []
    for label in ("0", "1"):
        folder = Path(base_dir) / label
        for csv_file in sorted(folder.glob(f"*{suffix}")):
            stem = csv_file.name.replace(suffix, "")
            fmt = fmap.get(stem) if fmap else ("old" if re.match(old_regex, stem)
                                              else "new" if re.match(new_regex, stem) else None)
            if fmt is None:
                continue
            df = pd.read_csv(csv_file)
            if df.empty:
                continue
            df["user_id"] = stem
            df["label"] = int(label)
            df["format"] = fmt
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).dropna().drop_duplicates()


def evaluate_subject_level(df_test: pd.DataFrame, pred_col: str):
    subject_true, subject_pred = [], []
    for _, udf in df_test.groupby("user_id"):
        subject_true.append(udf["label"].iloc[0])
        subject_pred.append(int(pd.Series(udf[pred_col]).mode()[0]))
    return subject_true, subject_pred


def train_and_evaluate_model(
    model_name: str,
    best_params: dict,
    features: list[str],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
):
    X_train = train_df[features]
    y_train = train_df["label"]
    X_test = test_df[features]
    y_test = test_df["label"]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    if model_name in TUNING_GRIDS:
        cfg = TUNING_GRIDS[model_name]
        clf = cfg["model"](**{**cfg["fixed"], **best_params})
        clf.fit(X_train_s, y_train)
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X_test_s)[:, 1]
        elif hasattr(clf, "decision_function"):
            probs = clf.decision_function(X_test_s)
        else:
            probs = clf.predict(X_test_s)
        preds = (np.asarray(probs) > 0.5).astype(int)
    elif model_name == "CNN":
        X_tr_dl = X_train_s.reshape(X_train_s.shape[0], X_train_s.shape[1], 1)
        X_te_dl = X_test_s.reshape(X_test_s.shape[0], X_test_s.shape[1], 1)
        model = build_cnn((X_tr_dl.shape[1], 1))
        model.fit(X_tr_dl, y_train, epochs=15, batch_size=32, verbose=0)
        raw_preds = model.predict(X_te_dl, verbose=0)
        preds = (raw_preds > 0.5).astype("int32").flatten()
    elif model_name == "Transformer":
        X_tr_dl = X_train_s.reshape(X_train_s.shape[0], X_train_s.shape[1], 1)
        X_te_dl = X_test_s.reshape(X_test_s.shape[0], X_test_s.shape[1], 1)
        model = build_transformer((X_tr_dl.shape[1], 1))
        model.fit(X_tr_dl, y_train, epochs=15, batch_size=32, verbose=0)
        raw_preds = model.predict(X_te_dl, verbose=0)
        preds = (raw_preds > 0.5).astype("int32").flatten()
    else:
        print(f"Skipping {model_name}: unknown model type")
        return None

    df_test_copy = test_df.copy()
    df_test_copy["pred"] = preds

    w_acc = accuracy_score(y_test, preds)
    w_p, w_r, w_f, _ = precision_recall_fscore_support(
        y_test, preds, average="weighted", zero_division=0
    )

    sub_true, sub_pred = evaluate_subject_level(df_test_copy, "pred")
    s_acc = accuracy_score(sub_true, sub_pred)
    s_p, s_r, s_f, _ = precision_recall_fscore_support(
        sub_true, sub_pred, average="weighted", zero_division=0
    )

    return {
        "window_accuracy": w_acc,
        "window_precision": w_p,
        "window_recall": w_r,
        "window_f1": w_f,
        "subject_accuracy": s_acc,
        "subject_precision": s_p,
        "subject_recall": s_r,
        "subject_f1": s_f,
    }


def pick_best_per_model(results_df: pd.DataFrame) -> pd.DataFrame:
    """Pick best row per model by subject_f1, then window_f1."""
    df = results_df.copy()
    df["_score"] = df["subject_f1"] * 1000 + df["window_f1"]
    best_idx = df.groupby("model")["_score"].idxmax()
    return df.loc[best_idx].copy()


def main():
    parser = argparse.ArgumentParser(
        description="Compare old-format vs new-format inference using best unified-pipeline configs."
    )
    parser.add_argument(
        "--results-csv",
        default="unified_pipeline_results.csv",
        help="Path to unified pipeline results CSV",
    )
    parser.add_argument(
        "--base-dir", default="data", help="Root data folder with 0/ and 1/"
    )
    parser.add_argument(
        "--output", default="old_new_comparison.csv", help="Output CSV path"
    )
    args = parser.parse_args()

    results = pd.read_csv(args.results_csv)
    best_rows = pick_best_per_model(results)

    old_regex = r"^(?!E_)"
    new_regex = r"^E_"

    out_rows = []
    for _, row in best_rows.iterrows():
        model_name = row["model"]
        win_size = row["window_size"]
        features = [f.strip() for f in row["selected_features"].split(",")]
        params = (
            eval(row["best_params"])
            if row["best_params"] != "fixed_architecture"
            else {}
        )

        df_all = load_windowed_data(args.base_dir, win_size, old_regex, new_regex)
        if df_all.empty:
            print(f"Skipping {model_name}: no data for window {win_size}")
            continue

        # Train on all data, test separately on old/new formats
        gss = GroupShuffleSplit(
            n_splits=1, train_size=(1 - TEST_SIZE), random_state=RANDOM_STATE
        )
        train_idx, test_idx = next(
            gss.split(df_all, df_all["label"], groups=df_all["user_id"])
        )
        train_df = df_all.iloc[train_idx]
        test_df = df_all.iloc[test_idx]

        for fmt in ("old", "new"):
            fmt_test = test_df[test_df["format"] == fmt]
            if fmt_test.empty or fmt_test["label"].nunique() < 2:
                continue
            metrics = train_and_evaluate_model(
                model_name, params, features, train_df, fmt_test
            )
            if metrics is None:
                continue
            out_rows.append(
                {
                    "model": model_name,
                    "window_size": win_size,
                    "format": fmt,
                    "test_users": fmt_test["user_id"].nunique(),
                    "test_windows": len(fmt_test),
                    **metrics,
                }
            )

    out_df = pd.DataFrame(out_rows)
    out_df = out_df.sort_values(["model", "format"])
    out_df.to_csv(args.output, index=False)
    print(out_df.to_string(index=False))
    print(f"\nSaved comparison to {args.output}")


if __name__ == "__main__":
    main()
