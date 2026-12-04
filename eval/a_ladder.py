#!/usr/bin/env python3
"""Phase A: baseline ladder for driver-passenger attribution.

Rungs:
  B0a naive absolute-mm midpoint  (x_mm > W_mm/2, W from the 76 u/mm claim)
  B0b format-aware normalized-X midpoint (raw/native_max > d, d tuned on train)
  B1  low-overhead heuristics: 1-feature stumps + small logistic models
  B2  lightweight ML references: RandomForest / XGBoost / SVM on the paper's
      best 5-sec configuration (window 1 s, 15 features)

Split replicates unified_pipeline.py: GroupShuffleSplit(train_size=0.8,
random_state=84, groups=user_id) over all win1 windows. Metrics on the test
side only, window- and session-level. Outputs eval/table_ladder.csv.
"""
import json
import os
import re
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(BASE, "eval")
MANIFEST = os.path.join(BASE, "data", "manifest.json")
META = os.path.join(EV, "sessions_meta.csv")
CFG = os.path.join(BASE, "config", "best_per_model_configs_5sec.json")
RANDOM_STATE, TEST_SIZE, WKEY = 84, 0.2, "1.0"

FIFTEEN_RF = ["tap_regularity", "duty_cycle", "latency_volatility", "mean_x_mm",
              "burstiness_score", "click_duration_s", "start_y_mm", "start_x_mm",
              "end_x_mm", "end_y_mm", "click_latency_s", "mean_y_mm",
              "e2e_intercept_mm", "max_deviation_mm", "avg_vel_mm_s"]


def load_windows():
    manifest = json.load(open(MANIFEST))[WKEY]
    dfs = []
    for it in manifest:
        df = pd.read_csv(os.path.join(BASE, it["path"]))
        df["user_id"] = it["user_id"]
        dfs.append(df)
    d = pd.concat(dfs, ignore_index=True).dropna().drop_duplicates()
    meta = pd.read_csv(META)
    agg = meta.groupby("user_id", as_index=False).agg(
        {"format": "first", "native_max_x": "first", "label": "first"})
    # session labels equal per label-dir; keep meta label for sanity
    d = d.merge(agg[["user_id", "format", "native_max_x"]], on="user_id", how="left")
    assert d["format"].notna().all(), "sessions missing from meta"
    # normalized X: x_mm = raw/76 -> raw = x_mm*76; norm = raw/native_max
    for c in ("mean_x_mm", "start_x_mm", "end_x_mm"):
        d[c.replace("_mm", "_norm")] = d[c] * 76.0 / d["native_max_x"]
    # sanity vs manifest label
    d = d.merge(agg[["user_id"]].assign(meta_y=agg["label"]), on="user_id", how="left")
    return d


def sess_metrics(df, pred):
    out = {}
    g = df.groupby("user_id")
    subj_true = g["label"].agg(lambda s: s.mode()[0])
    subj_pred = df.assign(_p=pred).groupby("user_id")["_p"].agg(lambda s: pd.Series(s).mode()[0])
    return {"sess_acc": accuracy_score(subj_true, subj_pred),
            "sess_f1": f1_score(subj_true, subj_pred, average="weighted",
                                zero_division=0)}


def w_metrics(y, p):
    return {"win_acc": accuracy_score(y, p),
            "win_prec": precision_score(y, p, average="weighted", zero_division=0),
            "win_rec": recall_score(y, p, average="weighted", zero_division=0),
            "win_f1": f1_score(y, p, average="weighted", zero_division=0)}


def tune_threshold(x, y, lo, hi, step):
    """Search '>' and '<' directions; return (best_t, direction, best_f1)."""
    t = lo
    best = (-1.0, ">", lo)
    while t <= hi + 1e-12:
        for direct in (">", "<"):
            pv = (x > t).astype(int) if direct == ">" else (x < t).astype(int)
            f = f1_score(y, pv, average="weighted", zero_division=0)
            if f > best[0]:
                best = (f, direct, t)
        t += step
    return best[2], best[1], best[0]


def per_format(df, pred):
    res = {}
    for fmt, grp in df.groupby("format"):
        idx = grp.index
        res[fmt] = round(f1_score(grp["label"], np.asarray(pred)[idx],
                                  average="weighted", zero_division=0), 4)
    return res


def main():
    d = load_windows()
    gss = GroupShuffleSplit(n_splits=1, train_size=1 - TEST_SIZE, random_state=RANDOM_STATE)
    tr_idx, te_idx = next(gss.split(d, d["label"], groups=d["user_id"]))
    tr, te = d.iloc[tr_idx].reset_index(drop=True), d.iloc[te_idx].reset_index(drop=True)
    rows_out = []

    def record(rung, extra, y, p, df, latency=None):
        m = w_metrics(y, p); m.update(sess_metrics(df, p))
        m["fmt"] = str(per_format(df, p))
        m.update(extra); m["rung"] = rung
        if latency is not None:
            m["per_win_ms_proxy"] = round(latency * 1e3, 4)
        rows_out.append(m)

    # ---- B0a naive absolute-mm midpoint (W = 16383/76) ----
    W_mm = 16383 / 76.0
    p = (te["mean_x_mm"].values > W_mm / 2).astype(int)
    record("B0a_abs_mm_midpoint", {"params": f"x_mm>{W_mm/2:.1f}"},
           te["label"].values, p, te)

    # ---- B0b normalized midpoint, delta tuned on train ----
    dt, direct, _ = tune_threshold(tr["mean_x_norm"].values, tr["label"].values, 0.30, 0.70, 0.02)
    p = (te["mean_x_norm"].values > dt).astype(int) if direct == ">" else (te["mean_x_norm"].values < dt).astype(int)
    record("B0b_normX_midpoint", {"params": f"normX{direct}{dt:.2f}"},
           te["label"].values, p, te)

    # ---- B1 stumps on cadence features ----
    stumps = {"tap_regularity": (0.0, 3.0, 0.05),
              "duty_cycle": (0.0, 1.0, 0.02),
              "latency_volatility": (0.0, 5.0, 0.05),
              "burstiness_score": (-1.0, 1.0, 0.05)}
    for feat, (lo, hi, step) in stumps.items():
        t, direct, _ = tune_threshold(tr[feat].values, tr["label"].values, lo, hi, step)
        p = (te[feat].values > t).astype(int) if direct == ">" else (te[feat].values < t).astype(int)
        record("B1_stump", {"params": f"{feat}{direct}{t:.2f}"},
               te["label"].values, p, te)

    # ---- B1b tiny logistic models ----
    for k, feats in [("logit2", ["tap_regularity", "duty_cycle"]),
                     ("logit4", ["tap_regularity", "duty_cycle",
                                 "latency_volatility", "burstiness_score"])]:
        sc = StandardScaler().fit(tr[feats])
        lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        lr.fit(sc.transform(tr[feats]), tr["label"])
        t0 = time.perf_counter()
        for _ in range(200):
            lr.predict(sc.transform(te[feats].iloc[[0]]))
        lat = (time.perf_counter() - t0) / 200
        p = lr.predict(sc.transform(te[feats]))
        record("B1_" + k, {"params": "+".join(f[:12] for f in feats)},
               te["label"].values, p, te, latency=lat)

    # ---- B2 ML references on the paper's 5-sec config features ----
    feats15 = [f for f in FIFTEEN_RF if f in d.columns]
    ml_models = []
    ml_models.append(("RandomForest", RandomForestClassifier(
        n_estimators=100, max_depth=6, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1)))
    ml_models.append(("XGBoost", XGBClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=5, random_state=RANDOM_STATE,
        eval_metric="logloss", tree_method="hist", n_jobs=-1)))
    ml_models.append(("SVM-RBF", SVC(kernel="rbf", probability=True,
                                     random_state=RANDOM_STATE)))
    cfg = {c["model"].replace(" ", "").replace("(", "").replace(")", "").replace("1D", ""): c
           for c in json.load(open(CFG))}
    hp = {"RandomForest": eval(cfg["RandomForest"]["best_params"]),
          "XGBoost": eval(cfg["XGBoost"]["best_params"]),
          "SVM-RBF": eval(cfg["SVM-RBF"]["best_params"])}
    feats_by_model = {"RandomForest": feats15,
                      "XGBoost": [f.strip() for f in cfg["XGBoost"]["selected_features"].split(",")],
                      "SVM-RBF": [f.strip() for f in cfg["SVM-RBF"]["selected_features"].split(",")]}
    for name, mdl in ml_models:
        feats = [f for f in feats_by_model[name] if f in d.columns]
        if "class_weight" not in hp[name] and hasattr(mdl, "class_weight"):
            hp[name]["class_weight"] = "balanced"
        mdl = mdl.set_params(**{k: v for k, v in hp[name].items() if k != "class_weight"})
        if hasattr(mdl, "class_weight"):
            mdl = mdl.set_params(class_weight="balanced")
        sc = StandardScaler().fit(tr[feats])
        mdl.fit(sc.transform(tr[feats]), tr["label"])
        p = mdl.predict(sc.transform(te[feats]))
        record("B2_ML_" + name,
               {"params": f"k={len(feats)},win={WKEY}s," +
                          ",".join(f"{k}={v}" for k, v in sorted(hp[name].items())[:3])},
               te["label"].values, p, te)

    out = pd.DataFrame(rows_out)
    cols = ["rung", "params", "win_acc", "win_prec", "win_rec", "win_f1",
            "sess_acc", "sess_f1", "fmt", "per_win_ms_proxy"]
    out = out[[c for c in cols if c in out.columns]]
    out_path = os.path.join(EV, "table_ladder.csv")
    out.to_csv(out_path, index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print(f"\nn_windows={len(d)}  train_sess={tr['user_id'].nunique()} "
          f"test_sess={te['user_id'].nunique()}  -> {out_path}")


if __name__ == "__main__":
    main()
