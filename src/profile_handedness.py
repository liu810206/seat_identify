#!/usr/bin/env python3
"""Profile model performance by user handedness.

Maps each user/session to their dominant hand, then evaluates the best model
configuration per model family separately on right-handed and left-handed users.

Handedness is read from config/participants.csv (P01...P27); session ids are
mapped to participants through config/sessions.csv.

Outputs:
    - handedness_profile.csv
    - handedness_profile.png
    - handedness_profile.pdf
"""

import argparse
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

import tensorflow as tf
from tensorflow.keras.layers import (Conv1D, Dense, Dropout, Flatten,
                                     GlobalAveragePooling1D, Input,
                                     LayerNormalization, MultiHeadAttention)
from tensorflow.keras.models import Model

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

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HAND = None
_SESSION_PART = None


def _handedness_map():
    global _HAND
    if _HAND is None:
        table = pd.read_csv(os.path.join(BASE, "config", "participants.csv"))
        _HAND = dict(zip(table["participant_id"], table["handedness"]))
    return _HAND


def _session_map():
    global _SESSION_PART
    if _SESSION_PART is None:
        table = pd.read_csv(os.path.join(BASE, "config", "sessions.csv"))
        _SESSION_PART = dict(zip(table["session_id"], table["participant_id"]))
    return _SESSION_PART


def infer_handedness(filename_stem: str) -> str | None:
    """Look up handedness via the anonymized session -> participant mapping."""
    participant = _session_map().get(filename_stem)
    return _handedness_map().get(participant) if participant else None


def load_windowed_data(base_dir: str, win_size: float) -> pd.DataFrame:
    """Load all window CSVs and tag each row with user_id and handedness."""
    suffix = f"_win{win_size}.csv"
    frames = []
    for label in ("0", "1"):
        folder = os.path.join(base_dir, label)
        if not os.path.exists(folder):
            continue
        for csv_file in sorted(glob.glob(os.path.join(folder, f"*{suffix}"))):
            stem = os.path.basename(csv_file).replace(suffix, "")
            hand = infer_handedness(stem)
            if hand is None:
                continue
            df = pd.read_csv(csv_file)
            if df.empty:
                continue
            df["user_id"] = stem
            df["label"] = int(label)
            df["handedness"] = hand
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


def build_cnn(input_shape):
    inputs = Input(shape=input_shape)
    x = Conv1D(32, 3, activation="relu", padding="same")(inputs)
    x = Flatten()(x)
    x = Dense(16, activation="relu")(x)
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


def train_and_evaluate_model(model_name, best_params, features, train_df, test_df):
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
        X_tr_dl = X_train_s.reshape(-1, X_train_s.shape[1], 1)
        X_te_dl = X_test_s.reshape(-1, X_test_s.shape[1], 1)
        model = build_cnn((X_tr_dl.shape[1], 1))
        model.fit(X_tr_dl, y_train, epochs=15, batch_size=32, verbose=0)
        raw_preds = model.predict(X_te_dl, verbose=0)
        preds = (raw_preds > 0.5).astype("int32").flatten()
    elif model_name == "Transformer":
        X_tr_dl = X_train_s.reshape(-1, X_train_s.shape[1], 1)
        X_te_dl = X_test_s.reshape(-1, X_test_s.shape[1], 1)
        model = build_transformer((X_tr_dl.shape[1], 1))
        model.fit(X_tr_dl, y_train, epochs=15, batch_size=32, verbose=0)
        raw_preds = model.predict(X_te_dl, verbose=0)
        preds = (raw_preds > 0.5).astype("int32").flatten()
    else:
        return None

    df_test_copy = test_df.copy()
    df_test_copy["pred"] = preds

    w_acc = accuracy_score(y_test, preds)
    w_p, w_r, w_f, _ = precision_recall_fscore_support(y_test, preds, average="weighted", zero_division=0)

    sub_true, sub_pred = evaluate_subject_level(df_test_copy, "pred")
    s_acc = accuracy_score(sub_true, sub_pred)
    s_p, s_r, s_f, _ = precision_recall_fscore_support(sub_true, sub_pred, average="weighted", zero_division=0)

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
    df = results_df.copy()
    df["_score"] = df["subject_f1"] * 1000 + df["window_f1"]
    best_idx = df.groupby("model")["_score"].idxmax()
    return df.loc[best_idx].copy()


def main():
    parser = argparse.ArgumentParser(description="Profile model performance by user handedness.")
    parser.add_argument("--results-csv", default="results/unified_pipeline_results.csv", help="Results CSV")
    parser.add_argument("--base-dir", default="data", help="Raw data folder")
    parser.add_argument("--output", default="results/handedness_profile", help="Output file stem")
    args = parser.parse_args()

    results = pd.read_csv(args.results_csv)
    if "is_ranking_sweep" in results.columns:
        results = results[(results["is_ranking_sweep"] == False) | (results["is_ranking_sweep"].isna())]
    best_rows = pick_best_per_model(results)

    out_rows = []
    for _, row in best_rows.iterrows():
        model_name = row["model"]
        win_size = row["window_size"]
        features = [f.strip() for f in row["selected_features"].split(",")]
        params = eval(row["best_params"]) if row["best_params"] != "fixed_architecture" else {}

        df_all = load_windowed_data(args.base_dir, win_size)
        if df_all.empty:
            print(f"Skipping {model_name}: no data for window {win_size}")
            continue

        # Train on all data, test separately by handedness
        gss = GroupShuffleSplit(n_splits=1, train_size=(1 - TEST_SIZE), random_state=RANDOM_STATE)
        train_idx, test_idx = next(gss.split(df_all, df_all["label"], groups=df_all["user_id"]))
        train_df = df_all.iloc[train_idx]
        test_df = df_all.iloc[test_idx]

        for hand in ("Right", "Left"):
            hand_test = test_df[test_df["handedness"] == hand]
            if hand_test.empty or hand_test["label"].nunique() < 2:
                continue
            metrics = train_and_evaluate_model(model_name, params, features, train_df, hand_test)
            if metrics is None:
                continue
            out_rows.append({
                "model": model_name,
                "window_size": win_size,
                "handedness": hand,
                "test_users": hand_test["user_id"].nunique(),
                "test_windows": len(hand_test),
                **metrics,
            })

    out_df = pd.DataFrame(out_rows)
    out_df = out_df.sort_values(["model", "handedness"])
    out_df.to_csv(f"{args.output}.csv", index=False)
    print(out_df.to_string(index=False))
    print(f"\nSaved handedness profile to {args.output}.csv")
    plot_handedness(out_df, args.output)


def plot_handedness(df: pd.DataFrame, output_stem: str):
    models = df["model"].unique()
    x = np.arange(len(models))
    width = 0.35

    right_scores = []
    left_scores = []
    for m in models:
        right = df[(df["model"] == m) & (df["handedness"] == "Right")]["subject_f1"]
        left = df[(df["model"] == m) & (df["handedness"] == "Left")]["subject_f1"]
        right_scores.append(right.iloc[0] if len(right) else 0)
        left_scores.append(left.iloc[0] if len(left) else 0)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width / 2, right_scores, width, label="Right", color="dodgerblue")
    ax.bar(x + width / 2, left_scores, width, label="Left", color="orangered")

    ax.set_ylabel("Subject F1", fontsize=14)
    ax.set_xlabel("Model", fontsize=14)
    ax.set_title("Model Performance by Handedness", fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.legend(fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for i, (r, l) in enumerate(zip(right_scores, left_scores)):
        ax.text(i - width / 2, r + 0.02, f"{r:.3f}", ha="center", fontsize=10)
        ax.text(i + width / 2, l + 0.02, f"{l:.3f}", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(f"{output_stem}.png", dpi=300)
    plt.savefig(f"{output_stem}.pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved {output_stem}.png and {output_stem}.pdf")


if __name__ == "__main__":
    main()
