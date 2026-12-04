#!/usr/bin/env python3
"""Phase B: time-to-identify (TTI) replay on raw timestamped logs.

Reimplements the exact windowing/feature logic of
hex_to_ml_features_strokes_v2.py (win 1 s, stride 0.5 s, >=5 raw samples,
max 300 strokes, streaming 20-stroke cadence history) but keeps per-window
start timestamps.

Validation: regenerates features for reference sessions and compares against
the existing data/<label>/<uid>_win1.csv files.

Rungs (trained on regenerated windows with the Phase-A split, rs=84):
  B0a abs-mm midpoint, B0b norm-X midpoint (tuned), B1 stump (tuned),
  B2 RandomForest (paper best hyperparams, 15 features).

TTI policy (stable-pair): a rung declares once two consecutive windows agree;
declaration time = second window end minus first touch. Also accuracy-at-t =
majority of valid windows started before t. Outputs eval/tti_sessions.csv,
eval/tti_summary.json, eval/figs/fig_tti.{pdf,png}.
"""
import json
import os
import re
import sys
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(BASE, "eval")
FIGS = os.path.join(EV, "figs")
META = os.path.join(EV, "sessions_meta.csv")
X_RES_UNIT = 76.0
WIN, STRIDE, MAX_STROKES = 1.0, 0.5, 300
RS, TEST_SIZE = 84, 0.2
FIFTEEN = ["tap_regularity", "duty_cycle", "latency_volatility", "mean_x_mm",
           "burstiness_score", "click_duration_s", "start_y_mm", "start_x_mm",
           "end_x_mm", "end_y_mm", "click_latency_s", "mean_y_mm",
           "e2e_intercept_mm", "max_deviation_mm", "avg_vel_mm_s"]
LINE_RE = re.compile(
    r'\[\s*(?P<ts>[\d.]+)\].*?(?P<code>ABS_MT_POSITION_X|ABS_MT_POSITION_Y'
    r'|BTN_TOUCH|SYN_REPORT)\s+(?P<val>\w+)')
_HIST = {"latency": deque(maxlen=20), "dur": deque(maxlen=20), "ts": deque(maxlen=20)}


def extract_window_features(win_df):
    x_raw, y_raw = win_df["x"].values, win_df["y"].values
    x_mm, y_mm = x_raw / X_RES_UNIT, y_raw / 106.0
    t = win_df["t"].values
    dt = np.diff(t)
    dt[dt == 0] = 0.001
    dx_mm, dy_mm = np.diff(x_mm), np.diff(y_mm)
    step_dists = np.sqrt(dx_mm ** 2 + dy_mm ** 2)
    velocities = step_dists / dt
    accel = np.diff(velocities) / dt[1:] if len(velocities) > 1 else [0]
    total_dist_mm = np.sum(step_dists)
    displacement_mm = np.sqrt((x_mm[-1] - x_mm[0]) ** 2 + (y_mm[-1] - y_mm[0]) ** 2)
    efficiency = displacement_mm / total_dist_mm if total_dist_mm > 0 else 1.0
    angle = np.degrees(np.arctan2(y_mm[-1] - y_mm[0], x_mm[-1] - x_mm[0]))
    curvature = total_dist_mm / displacement_mm if displacement_mm > 0 else 1.0
    start_x_mm, start_y_mm, end_x_mm, end_y_mm = x_mm[0], y_mm[0], x_mm[-1], y_mm[-1]
    mean_x_mm, mean_y_mm = float(np.mean(x_mm)), float(np.mean(y_mm))
    dx_e2e, dy_e2e = end_x_mm - start_x_mm, end_y_mm - start_y_mm
    e2e_len = np.sqrt(dx_e2e ** 2 + dy_e2e ** 2)
    max_deviation_mm = (float(np.max(np.abs(dy_e2e * (start_x_mm - x_mm)
                        - dx_e2e * (start_y_mm - y_mm)) / e2e_len))
                        if e2e_len > 0 else 0.0)
    e2e_intercept_mm = (start_y_mm - (dy_e2e / dx_e2e) * start_x_mm
                        if (len(x_mm) >= 2 and not np.isclose(end_x_mm, start_x_mm))
                        else start_x_mm)
    intervals = list(_HIST["latency"])
    if intervals:
        mean_isi, std_isi = np.mean(intervals), np.std(intervals)
        tap_regularity = std_isi / mean_isi if mean_isi > 0 else 0
        burstiness = ((std_isi - mean_isi) / (std_isi + mean_isi)
                      if (std_isi + mean_isi) > 0 else 0)
    else:
        std_isi, tap_regularity, burstiness = 0.0, 0.5, 0.0
    time_span = (_HIST["ts"][-1] - _HIST["ts"][0]) if len(_HIST["ts"]) > 1 else 0.01
    duty_cycle = (sum(_HIST["dur"]) / time_span if _HIST["dur"] else 0.0)
    return {
        "start_x_mm": start_x_mm, "start_y_mm": start_y_mm,
        "end_x_mm": end_x_mm, "end_y_mm": end_y_mm,
        "mean_x_mm": mean_x_mm, "mean_y_mm": mean_y_mm,
        "x_displacement_mm": end_x_mm - start_x_mm,
        "y_displacement_mm": end_y_mm - start_y_mm,
        "max_deviation_mm": max_deviation_mm, "e2e_intercept_mm": e2e_intercept_mm,
        "avg_vel_mm_s": np.mean(velocities), "std_vel_mm_s": np.std(velocities),
        "max_accel_mm_s2": (np.max(np.abs(accel)) if len(accel) else 0),
        "curvature": curvature, "max_vel_mm_s": np.max(velocities),
        "angle_deg": angle, "efficiency": efficiency, "duty_cycle": duty_cycle,
        "latency_volatility": std_isi, "tap_regularity": tap_regularity,
        "burstiness_score": burstiness,
        "click_duration_s": win_df["click_dur"].iloc[0],
        "click_latency_s": win_df["latency"].iloc[0],
    }


def gen_session(log_path, label, uid):
    """Parse the log and return windows with t_win_start, replicating v2."""
    _HIST["latency"].clear(); _HIST["dur"].clear(); _HIST["ts"].clear()
    raw_points, current_stroke_pts = [], []
    last_up_ts, current_start_ts = None, 0.0
    strokes, last_x, last_y = 0, None, None
    with open(log_path, "r", errors="ignore") as f:
        for line in f:
            m = LINE_RE.search(line)
            if not m:
                continue
            ts, code, val = float(m.group("ts")), m.group("code"), m.group("val")
            if code == "BTN_TOUCH":
                if val in ("DOWN", "00000001"):
                    current_start_ts = ts
                    _HIST["latency"].append(ts - last_up_ts if last_up_ts else 0)
                    _HIST["ts"].append(ts)
                    current_stroke_pts = []
                elif val in ("UP", "00000000") and current_start_ts > 0:
                    _HIST["dur"].append(ts - current_start_ts)
                    for pt in current_stroke_pts:
                        pt["click_dur"] = ts - current_start_ts
                        pt["latency"] = ts - last_up_ts if last_up_ts else 0
                        raw_points.append(pt)
                    last_up_ts = ts
                    strokes += 1
                    if strokes >= MAX_STROKES:
                        break
            elif code == "ABS_MT_POSITION_X":
                last_x = int(val, 16)
            elif code == "ABS_MT_POSITION_Y":
                last_y = int(val, 16)
            elif code == "SYN_REPORT" and current_start_ts > 0:
                if last_x is not None and last_y is not None:
                    current_stroke_pts.append({"t": ts, "x": last_x, "y": last_y})
    rp = pd.DataFrame(raw_points)
    if rp.empty:
        return pd.DataFrame()
    t_all = rp["t"]
    feats, starts = [], []
    curr, max_t = t_all.min(), t_all.max()
    while curr < max_t:
        win = rp[(t_all >= curr) & (t_all < curr + WIN)]
        if len(win) >= 5:
            feats.append(extract_window_features(win))
            starts.append(curr)
        if curr + STRIDE >= max_t:
            break
        curr += STRIDE
    out = pd.DataFrame(feats)
    if out.empty:
        return out
    out["t_win_start"], out["user_id"], out["label"] = starts, uid, label
    return out


def main():
    os.makedirs(FIGS, exist_ok=True)
    meta = pd.read_csv(META)

    # ---- validation against pipeline CSVs ----
    print("validation (uid, n_regen, n_pipeline, count_match, max_abs_diff):")
    n_checked = 0
    for _, r in meta.iterrows():
        cand = os.path.join(BASE, "data", str(r.label), f"{r.user_id}_win{WIN:.1f}.csv")
        if not os.path.exists(cand):
            continue
        mine = gen_session(os.path.join(BASE, r.log_path), r.label, r.user_id)
        theirs = pd.read_csv(cand)
        n_checked += 1
        if mine.empty or len(mine) != len(theirs):
            print(f"   {r.user_id}: n={len(mine)} vs {len(theirs)} MISMATCH")
            if n_checked >= 3:
                break
            continue
        common = [c for c in FIFTEEN if c in theirs.columns]
        maxdiff = float(np.nanmax(np.abs(
            mine[common].values - theirs[common].values)))
        print(f"   {r.user_id}: n={len(mine)} vs {len(theirs)} "
              f"max_abs_diff={maxdiff:.6f}")
        if n_checked >= 3:
            break

    # ---- regenerate all sessions ----
    frames = []
    for _, r in meta.iterrows():
        w = gen_session(os.path.join(BASE, r.log_path), r.label, r.user_id)
        if not w.empty:
            w["format"] = r.format
            frames.append(w)
    d = pd.concat(frames, ignore_index=True).dropna().drop_duplicates()
    d["mean_x_norm"] = d["mean_x_mm"] * 76.0 / d["user_id"].map(
        meta.set_index("user_id").native_max_x)
    print(f"regenerated: {len(d)} windows, {d['user_id'].nunique()} sessions")

    # ---- train rungs (same split rs=84) ----
    gss = GroupShuffleSplit(n_splits=1, train_size=1 - TEST_SIZE, random_state=RS)
    tr_i, te_i = next(gss.split(d, d["label"], groups=d["user_id"]))
    tr, te = d.iloc[tr_i].reset_index(drop=True), d.iloc[te_i].reset_index(drop=True)
    te_sess = sorted(te["user_id"].unique())

    def tune(x, y, grid):
        best = (-1.0, None, None)
        for t in grid:
            for direct in (">", "<"):
                p = (x > t).astype(int) if direct == ">" else (x < t).astype(int)
                f = f1_score(y, p, average="weighted", zero_division=0)
                if f > best[0]:
                    best = (f, t, direct)
        return best[1], best[2]

    delta, _ = tune(tr["mean_x_norm"].values, tr["label"].values,
                    np.round(np.arange(0.30, 0.71, 0.02), 2))
    rt, rdir = tune(tr["tap_regularity"].values, tr["label"].values,
                    np.round(np.arange(0.0, 3.01, 0.05), 2))

    feats = [f for f in FIFTEEN if f in d.columns]
    sc = StandardScaler().fit(tr[feats])
    rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                class_weight="balanced", random_state=RS, n_jobs=-1)
    rf.fit(sc.transform(tr[feats]), tr["label"])

    def rung_pred(w, rung):
        if rung == "B0a_abs_mm":
            return (w["mean_x_mm"] > 107.8).astype(int).values
        if rung == "B0b_normX":
            return (w["mean_x_norm"] > delta).astype(int).values
        if rung == "B1_stump":
            base = w["tap_regularity"]
            return ((base < rt) if rdir == "<" else (base > rt)).astype(int).values
        return rf.predict(sc.transform(w[feats]))

    RUNGS = ["B0a_abs_mm", "B0b_normX", "B1_stump", "B2_RF"]
    # precompute predictions per test session
    sess_pred = {}
    for uid in te_sess:
        w_all = d[d.user_id == uid].sort_values("t_win_start").reset_index(drop=True)
        if w_all.empty:
            continue
        t0 = w_all["t_win_start"].iloc[0]
        w_all["t_rel"] = w_all["t_win_start"] - t0
        sess_pred[uid] = (w_all, {r: rung_pred(w_all, r) for r in RUNGS})

    # ---- TTI per session/rung + accuracy-at-t ----
    AT = (1.0, 2.0, 3.0, 5.0, 10.0)
    rows = []
    for uid, (w_all, preds) in sess_pred.items():
        true = int(w_all["label"].iloc[0])
        for rung in RUNGS:
            pv = preds[rung]
            decl_t, decl_p = None, None
            for i in range(1, len(pv)):
                if pv[i - 1] == pv[i]:
                    decl_p = int(pv[i])
                    decl_t = float(w_all["t_rel"].iloc[i] + WIN)
                    break
            row = {"user_id": uid, "label": true, "rung": rung,
                   "n_windows": len(w_all), "decl_t": decl_t, "decl_p": decl_p,
                   "decl_correct": (None if decl_p is None else decl_p == true)}
            for t in AT:
                sel = pv[w_all["t_rel"].values < t]
                m = pd.Series(sel).mode()
                p_t = int(m.iloc[0]) if len(m) else None
                row[f"predAt{int(t)}"] = p_t
                row[f"correctAt{int(t)}"] = (None if p_t is None else p_t == true)
            row["session_len"] = float(w_all["t_rel"].iloc[-1] + WIN)
            rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(EV, "tti_sessions.csv"), index=False)

    summary = {}
    for rung in RUNGS:
        g = T[T.rung == rung]
        declared = g[g.decl_p.notna()]
        corr = declared[declared.decl_correct == True]  # noqa: E712
        entry = {"n_sessions": len(g),
                 "stable_declared_pct": round(100 * len(declared) / len(g), 1),
                 "stable_false_declare_pct": (round(100 * (1 - declared["decl_correct"].mean()), 1)
                                              if len(declared) else None),
                 "tti_p50_s": (round(float(corr["decl_t"].median()), 2)
                               if len(corr) else None),
                 "tti_p95_s": (round(float(corr["decl_t"].quantile(0.95)), 2)
                               if len(corr) else None)}
        for t in AT:
            v = g[g[f"predAt{int(t)}"].notna()]
            entry[f"acc_at_{int(t)}s"] = (round(float((v[f"predAt{int(t)}"] == v["label"]).mean()), 3)
                                          if len(v) else None)
            entry[f"covered_{int(t)}s"] = round(100 * len(v) / len(g), 1)
        summary[rung] = entry
    with open(os.path.join(EV, "tti_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))

    # ---- figure: accuracy vs time (efficient, precomputed) ----
    ts = np.arange(0.5, 20.01, 0.5)
    colors = {"B0a_abs_mm": "#888888", "B0b_normX": "#4477aa",
              "B1_stump": "#ee6677", "B2_RF": "#228833"}
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for rung in RUNGS:
        accs = []
        for t in ts:
            ok = []
            for uid, (w_all, preds) in sess_pred.items():
                t_rel = w_all["t_rel"].values
                sel = preds[rung][t_rel < t]
                m = pd.Series(sel).mode()
                if len(m):
                    ok.append(int(m.iloc[0]) == int(w_all["label"].iloc[0]))
            accs.append(np.mean(ok) if ok else np.nan)
        ax.plot(ts, accs, marker="o", markersize=2.5, linewidth=1.4,
                label=rung, color=colors[rung])
    ax.set_xlabel("time since first touch (s)")
    ax.set_ylabel("session-pool accuracy")
    ax.set_ylim(0.45, 1.02)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"fig_tti.{ext}"), dpi=200)
    plt.close(fig)
    print("wrote tti_sessions.csv, tti_summary.json, figs/fig_tti.*")


if __name__ == "__main__":
    main()
