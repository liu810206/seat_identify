import os, sys
import numpy as np
import pandas as pd
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
import compare_old_new_inference as C
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

RS, TEST_SIZE = 84, 0.2
OLD_RE, NEW_RE = r"^(?!E_)", r"^E_"
REGIMES = [("extended", "results/unified_pipeline_results_20s.csv"),
           ("constrained", "results/unified_pipeline_results_5sec.csv")]
tf.keras.utils.set_random_seed(RS)


def conf(y, p):
    return (int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()),
            int(((p == 0) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum()))


def predict(model, params, feats, tr, te):
    sc = StandardScaler()
    Xtr = sc.fit_transform(tr[feats]); Xte = sc.transform(te[feats])
    if model in C.TUNING_GRIDS:
        clf = C.TUNING_GRIDS[model]["model"](**{**C.TUNING_GRIDS[model]["fixed"], **params})
        clf.fit(Xtr, tr["label"])
        return (clf.predict_proba(Xte)[:, 1] > 0.5).astype(int)
    Xtr3 = Xtr.reshape(-1, Xtr.shape[1], 1); Xte3 = Xte.reshape(-1, Xte.shape[1], 1)
    net = C.build_cnn((Xtr3.shape[1], 1)) if model == "CNN" else C.build_transformer((Xtr3.shape[1], 1))
    net.fit(Xtr3, tr["label"], epochs=15, batch_size=32, verbose=0)
    return (net.predict(Xte3, verbose=0) > 0.5).astype("int32").flatten()


rows = []
for regime, csvname in REGIMES:
    res = pd.read_csv(os.path.join(BASE, csvname))
    if "is_ranking_sweep" in res:
        res = res[(res["is_ranking_sweep"] != True) | (res["is_ranking_sweep"].isna())]
    res = res.sort_values(["subject_f1", "window_f1"]).groupby("model").tail(1)
    for _, row in res.iterrows():
        model = row["model"]
        win = float(row["window_size"])
        feats = [f.strip() for f in row["selected_features"].split(",")]
        params = {} if row["best_params"] == "fixed_architecture" else eval(row["best_params"])
        df = C.load_windowed_data(os.path.join(BASE, "data"), win, OLD_RE, NEW_RE)
        gss = GroupShuffleSplit(n_splits=1, train_size=1 - TEST_SIZE, random_state=RS)
        tri, tei = next(gss.split(df, df["label"], groups=df["user_id"]))
        tr, te = df.iloc[tri], df.iloc[tei]
        for fmt in ("old", "new"):
            sub = te[te["format"] == fmt]
            if sub.empty or sub["label"].nunique() < 2:
                continue
            pred = predict(model, params, feats, tr, sub)
            y = sub["label"].values
            tp, fp, tn, fn = conf(y, pred)
            acc = accuracy_score(y, pred)
            p, r, f, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
            tmp = sub.assign(pred=pred)
            st = tmp.groupby("user_id").apply(lambda g: int(g["label"].iloc[0]), include_groups=False)
            sp = tmp.groupby("user_id")["pred"].agg(lambda s: int(pd.Series(s).mode()[0]))
            sacc = accuracy_score(st, sp)
            _, _, sf, _ = precision_recall_fscore_support(st, sp, average="weighted", zero_division=0)
            rows.append(dict(regime=regime, model=model, window_s=win, format=fmt,
                             n_windows=len(sub), acc=round(acc, 4), prec=round(p, 4),
                             f1=round(f, 4), fp=fp, fn=fn,
                             s_acc=round(sacc, 4), s_f1=round(sf, 4)))
            print(f"{regime:12s} {model:12s} {fmt}: n={len(sub)} acc={acc:.3f} f1={f:.3f} FP={fp} FN={fn}", flush=True)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(BASE, "eval", "he_confusion_papercfg.csv"), index=False)
print("wrote eval/he_confusion_papercfg.csv")
