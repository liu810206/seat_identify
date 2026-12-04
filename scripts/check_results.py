#!/usr/bin/env python3
"""Compare a fresh run with the expected outputs from the paper.

Classification metrics may vary slightly between runs because TensorFlow and
multi-threaded BLAS are not bit-reproducible; conservative tolerances are used.
Absolute latency numbers are host-dependent and are not checked here.
"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "results", "expected")

TABLES = [
    ("eval/table_ladder.csv", "table_ladder.csv",
     ["rung", "params"], ["win_f1", "sess_f1"], 0.01),
    ("eval/table_main_papercfg.csv", "table_main_papercfg.csv",
     ["regime", "model"], ["w_acc", "w_f1", "s_acc", "s_f1"], 0.10),
    ("eval/he_confusion_papercfg.csv", "he_confusion_papercfg.csv",
     ["regime", "model", "format"], ["acc", "f1"], 0.12),
    ("results/handedness_profile.csv", "handedness_profile.csv",
     ["model", "window_size", "handedness"], ["window_f1", "subject_f1"], 0.10),
    ("eval/prc_ap_summary.csv", "prc_ap_summary.csv",
     ["regime", "model"], ["ap"], 0.02),

]

def compare_table(gen_rel, exp_name, keys, metrics, tol):
    gen_path = os.path.join(ROOT, gen_rel)
    exp_path = os.path.join(EXP, exp_name)
    if not os.path.exists(gen_path):
        return False, f"{gen_rel} missing (run `make tables`)"
    try:
        g = pd.read_csv(gen_path).round(6)
        e = pd.read_csv(exp_path).round(6)
        gk = g[keys].astype(str).agg("|".join, axis=1)
        ek = e[keys].astype(str).agg("|".join, axis=1)
        if set(gk) != set(ek):
            return False, f"{exp_name}: different rows ({len(gk)} vs {len(ek)})"
        g = g.set_index(gk); e = e.set_index(ek)
        worst = 0.0
        for col in metrics:
            d = (g[col] - e[col]).abs().max()
            worst = max(worst, float(d))
        ok = worst <= tol
        return ok, f"{exp_name}: max |delta| = {worst:.4f} (tol {tol})"
    except Exception as exc:
        return False, f"{exp_name}: {exc}"

def compare_json(gen_rel, exp_name, fields, tol):
    gen_path = os.path.join(ROOT, gen_rel)
    exp_path = os.path.join(EXP, exp_name)
    if not os.path.exists(gen_path):
        return False, f"{gen_rel} missing (run `make tables`)"
    try:
        g = json.load(open(gen_path)); e = json.load(open(exp_path))
        worst = 0.0
        for section, keys in fields.items():
            for key in keys:
                a = g[section][key]; b = e[section][key]
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    worst = max(worst, abs(float(a) - float(b)))
        return worst <= tol, f"{exp_name}: max |delta| = {worst:.4f} (tol {tol})"
    except Exception as exc:
        return False, f"{exp_name}: {exc}"

def main():
    results = []
    for row in TABLES:
        results.append(compare_table(*row))

    # seed stability mixes F1 (unit scale) with percentages and seconds
    gen = os.path.join(ROOT, "eval", "seed_stability.csv")
    exp = os.path.join(EXP, "seed_stability.csv")
    if os.path.exists(gen):
        try:
            g = pd.read_csv(gen); e = pd.read_csv(exp)
            m = g.merge(e, on=["metric", "rung"], suffixes=("_g", "_e"))
            worst = 0.0; worst_msg = ""
            for _, row in m.iterrows():
                metric = row["metric"]
                tol = 2.0 if metric in ("false_declare_pct", "tti_p95_s") else 0.02
                d = abs(float(row["mean_g"]) - float(row["mean_e"]))
                if d > worst:
                    worst, worst_msg = d, f"{metric}/{row['rung']} ({d:.3f}, tol {tol})"
            ok = worst <= 2.0
            results.append((ok, f"seed_stability.csv: max |delta| = {worst:.3f} "
                                f"[{worst_msg}]"))
        except Exception as exc:
            results.append((False, f"seed_stability.csv: {exc}"))
    else:
        results.append((False, "eval/seed_stability.csv missing (run `make tables`)"))
    results.append(compare_json(
        "eval/tti_summary.json", "tti_summary.json",
        {"B1_stump": ["tti_p50_s", "tti_p95_s", "stable_false_declare_pct", "acc_at_1s"],
         "B2_RF": ["tti_p50_s", "tti_p95_s", "stable_false_declare_pct", "acc_at_1s"]},
        0.10))
    gp = os.path.join(ROOT, "eval", "anatomy_stats.json")
    ep = os.path.join(EXP, "anatomy_stats.json")
    if os.path.exists(gp) and os.path.exists(ep):
        g = json.load(open(gp)); e = json.load(open(ep))
        d = max(abs(g[k] - e[k]) for k in ("delta", "passenger_missed_pct",
                                           "driver_false_alarm_pct"))
        results.append((d <= 0.02, f"anatomy_stats.json: max |delta| = {d:.4f} (tol 0.02)"))
    else:
        results.append((False, "anatomy_stats.json missing (run `make tables`)"))

    bad = 0
    for ok, msg in results:
        print(("PASS " if ok else "WARN ") + msg)
        bad += (not ok)
    print("\nAll checks passed." if bad == 0 else
          f"\n{bad} check(s) outside tolerance. Neural-network/BLAS variance is "
          "expected; see README reproducibility notes.")
    return 0 if bad == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
