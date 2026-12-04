#!/usr/bin/env python3
"""Multi-seed stability check for the attribution ladder and TTI.

Reuses the bit-exact window replay in b_tti. For each seed: re-split 80/20 by
session, re-tune the two heuristic thresholds on train, re-fit RF/XGBoost/SVM,
recompute window- and session-level F1 per rung, and stable-pair TTI on the
held-out sessions. Writes eval/seed_stability.csv (mean/sd/min/max) and
eval/seed_stability_raw.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b_tti as B  # noqa: E402
from a_ladder import tune_threshold  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(BASE, "eval")
SEEDS = [84, 0, 1, 2, 3, 42]
TEST_SIZE = 0.2
FIFTEEN = B.FIFTEEN
WIN = B.WIN
RUNGS = ["B0a", "B0b", "B1_stump", "B2_RF", "B2_XGB", "B2_SVM"]
TTI_RUNGS = ["B0a", "B0b", "B1_stump", "B2_RF"]


def stable_pair(w_all, pv):
    """Return (declaration time, declared label) or (None, None)."""
    t0 = w_all["t_win_start"].iloc[0]
    t_rel = w_all["t_win_start"].values - t0
    for i in range(1, len(pv)):
        if pv[i - 1] == pv[i]:
            return float(t_rel[i] + WIN), int(pv[i])
    return None, None


def main():
    meta = pd.read_csv(os.path.join(EV, "sessions_meta.csv"))
    frames = []
    for _, r in meta.iterrows():
        w = B.gen_session(os.path.join(BASE, r.log_path), r.label, r.user_id)
        if not w.empty:
            frames.append(w)
    d = pd.concat(frames, ignore_index=True).dropna()
    feat_cols = [c for c in d.columns if c not in ("t_win_start", "format")]
    d = d.drop_duplicates(subset=feat_cols)
    d["mean_x_norm"] = d["mean_x_mm"] * 76.0 / d["user_id"].map(
        meta.set_index("user_id").native_max_x)
    feats = [f for f in FIFTEEN if f in d.columns]
    cfg = {c["model"]: c for c in json.load(open(os.path.join(BASE, "config", "best_per_model_configs_5sec.json")))}
    hp = {"B2_RF": {"max_depth": 6, "n_estimators": 100},
          "B2_XGB": eval(cfg["XGBoost"]["best_params"]),
          "B2_SVM": eval(cfg["SVM-RBF"]["best_params"])}
    feats_of = {"B2_RF": feats,
                "B2_XGB": [f.strip() for f in cfg["XGBoost"]["selected_features"].split(",")],
                "B2_SVM": [f.strip() for f in cfg["SVM-RBF"]["selected_features"].split(",")]}
    print(f"windows: {len(d)}  features: {len(feats)}", flush=True)

    rows = []
    for seed in SEEDS:
        gss = GroupShuffleSplit(n_splits=1, train_size=1 - TEST_SIZE, random_state=seed)
        tr_i, te_i = next(gss.split(d, d["label"], groups=d["user_id"]))
        tr = d.iloc[tr_i].reset_index(drop=True)
        te = d.iloc[te_i].reset_index(drop=True)

        delta, direct_d, _ = tune_threshold(tr["mean_x_norm"].values, tr["label"].values,
                                            0.30, 0.70, 0.02)
        rt, rdir, _ = tune_threshold(tr["tap_regularity"].values, tr["label"].values,
                                     0.0, 3.0, 0.05)

        models, scalers = {}, {}
        models["B2_RF"] = RandomForestClassifier(
            class_weight="balanced", random_state=seed, n_jobs=-1, **hp["B2_RF"])
        models["B2_XGB"] = XGBClassifier(
            random_state=seed, eval_metric="logloss", tree_method="hist",
            n_jobs=-1, **hp["B2_XGB"])
        models["B2_SVM"] = SVC(kernel="rbf", probability=False,
                               class_weight="balanced", random_state=seed,
                               **hp["B2_SVM"])
        for k in models:
            fk = [f for f in feats_of[k] if f in d.columns]
            feats_of[k] = fk
            scalers[k] = StandardScaler().fit(tr[fk])
            models[k].fit(scalers[k].transform(tr[fk]), tr["label"])

        def rung_pred(w, rung):
            if rung == "B0a":
                return (w["mean_x_mm"] > 107.8).astype(int).values
            if rung == "B0b":
                return (w["mean_x_norm"] > delta).astype(int).values
            if rung == "B1_stump":
                base = w["tap_regularity"]
                return ((base < rt) if rdir == "<" else (base > rt)).astype(int).values
            return models[rung].predict(scalers[rung].transform(w[feats_of[rung]]))

        for rung in RUNGS:
            p = rung_pred(te, rung)
            wf = f1_score(te["label"], p, average="weighted", zero_division=0)
            per_sess = te.assign(_p=p).groupby("user_id")["_p"].agg(
                lambda s: pd.Series(s).mode()[0])
            true_sess = te.groupby("user_id")["label"].agg(lambda s: s.mode()[0])
            sf = f1_score(true_sess, per_sess, average="weighted", zero_division=0)
            rows.append({"seed": seed, "metric": "win_f1", "rung": rung, "value": wf})
            rows.append({"seed": seed, "metric": "sess_f1", "rung": rung, "value": sf})

        for rung in TTI_RUNGS:
            times, n_decl, n_ok = [], 0, 0
            for uid in te["user_id"].unique():
                w_all = d[d.user_id == uid].sort_values("t_win_start").reset_index(drop=True)
                if w_all.empty:
                    continue
                t, p = stable_pair(w_all, rung_pred(w_all, rung))
                if p is not None:
                    n_decl += 1
                    if p == int(w_all["label"].iloc[0]):
                        n_ok += 1
                        times.append(t)
            rows.append({"seed": seed, "metric": "tti_p50_s", "rung": rung,
                         "value": float(np.median(times)) if times else np.nan})
            rows.append({"seed": seed, "metric": "tti_p95_s", "rung": rung,
                         "value": float(np.quantile(times, 0.95)) if times else np.nan})
            rows.append({"seed": seed, "metric": "false_declare_pct", "rung": rung,
                         "value": 100.0 * (1 - n_ok / n_decl) if n_decl else np.nan})
        print(f"seed {seed}: Δ={delta:.2f} stump_reg{rdir}{rt:.2f} done", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(EV, "seed_stability_raw.csv"), index=False)
    agg = (R.groupby(["metric", "rung"])["value"]
           .agg(["mean", "std", "min", "max"]).reset_index())
    agg.to_csv(os.path.join(EV, "seed_stability.csv"), index=False)
    pd.set_option("display.width", 170)
    pd.set_option("display.max_rows", 100)
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
