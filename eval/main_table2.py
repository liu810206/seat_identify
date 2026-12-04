import json, os, sys, time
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


def metrics(y, p):
    a = accuracy_score(y, p)
    pr, rc, f, _ = precision_recall_fscore_support(y, p, average="weighted", zero_division=0)
    return a, pr, rc, f


def predict(model, params, feats, tr, te):
    sc = StandardScaler()
    Xtr = sc.fit_transform(tr[feats]); Xte = sc.transform(te[feats])
    if model in C.TUNING_GRIDS:
        cfg = C.TUNING_GRIDS[model]
        clf = cfg["model"](**{**cfg["fixed"], **params})
        clf.fit(Xtr, tr["label"])
        probs = clf.predict_proba(Xte)[:, 1]
        return (probs > 0.5).astype(int)
    Xtr3 = Xtr.reshape(-1, Xtr.shape[1], 1); Xte3 = Xte.reshape(-1, Xte.shape[1], 1)
    net = C.build_cnn((Xtr3.shape[1], 1)) if model == "CNN" else C.build_transformer((Xtr3.shape[1], 1))
    net.fit(Xtr3, tr["label"], epochs=15, batch_size=32, verbose=0)
    raw = net.predict(Xte3, verbose=0)
    return (raw > 0.5).astype(int).flatten()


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
        pred = predict(model, params, feats, tr, te)
        wa, wp, wr, wf = metrics(te["label"].values, pred)
        tmp = te.assign(pred=pred)
        st = tmp.groupby("user_id").apply(lambda g: int(g["label"].iloc[0]), include_groups=False)
        sp = tmp.groupby("user_id")["pred"].agg(lambda s: int(pd.Series(s).mode()[0]))
        sa, spp, sr, sf = metrics(st.values, sp.values)
        rows.append(dict(regime=regime, model=model, window_s=win, k=len(feats),
                         w_acc=wa, w_prec=wp, w_rec=wr, w_f1=wf,
                         s_acc=sa, s_prec=spp, s_rec=sr, s_f1=sf))
        print(f"{regime:12s} {model:14s} win={win:>4} k={len(feats):>2} wF1={wf:.3f} sF1={sf:.3f}", flush=True)
out = pd.DataFrame(rows).round(4)
out.to_csv(os.path.join(BASE, "eval", "table_main_papercfg.csv"), index=False)
print("wrote eval/table_main_papercfg.csv")
