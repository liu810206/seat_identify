"""Unified pipeline: sweep window/stroke combos + feature selection + hyperparameter tuning."""
import os
# GPU/cuDNN setup must happen BEFORE importing tensorflow
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import argparse
import glob
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import mode
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit, ParameterGrid
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (Conv1D, Dense, Flatten, Dropout, Input,
                                     MultiHeadAttention, LayerNormalization,
                                     GlobalAveragePooling1D)


TEST_SIZE = 0.2
RANDOM_STATE = 84

TUNING_GRIDS = {
    'RandomForest': {
        'model': RandomForestClassifier,
        'fixed': {'class_weight': 'balanced', 'random_state': RANDOM_STATE, 'n_jobs': -1},
        'grid': {
            'n_estimators': [100, 200, 300],
            'max_depth': [6, 10, 15, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2, 4]
        }
    },
    'XGBoost': {
        'model': XGBClassifier,
        'fixed': {'random_state': RANDOM_STATE, 'eval_metric': 'logloss', 'tree_method': 'hist', 'n_jobs': -1},
        'grid': {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.05, 0.1],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        }
    },
    'SVM-RBF': {
        'model': SVC,
        'fixed': {'kernel': 'rbf', 'probability': True, 'class_weight': 'balanced', 'random_state': RANDOM_STATE},
        'grid': {
            'C': [0.1, 0.5, 1.0, 2.0, 5.0],
            'gamma': ['scale', 'auto', 0.01, 0.1]
        }
    },
    'MLP': {
        'model': MLPClassifier,
        'fixed': {'max_iter': 1000, 'random_state': RANDOM_STATE},
        'grid': {
            'hidden_layer_sizes': [(32,), (64,), (64, 32)],
            'alpha': [0.0001, 0.001, 0.01],
            'learning_rate_init': [0.001, 0.01],
            'activation': ['relu', 'tanh']
        }
    }
}


def load_sweep_data(base_dir, win_size):
    suffix = f"_win{win_size}.csv"
    combined = []
    for label in ['0', '1']:
        folder = os.path.join(base_dir, label)
        if not os.path.exists(folder):
            continue
        paths = glob.glob(os.path.join(folder, f'*{suffix}'))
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


def rank_features(X_train, y_train, feature_names):
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)

    rf = RandomForestClassifier(n_estimators=200, max_depth=12,
                                class_weight='balanced', random_state=RANDOM_STATE)
    rf.fit(X_train, y_train)
    rf_imp = rf.feature_importances_

    xgb = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=5,
                        random_state=RANDOM_STATE, eval_metric='logloss')
    xgb.fit(X_train, y_train)
    xgb_imp = xgb.feature_importances_

    lda = LinearDiscriminantAnalysis()
    lda.fit(X_train, y_train)
    lda_imp = np.abs(lda.coef_[0])

    mi = mutual_info_classif(X_train, y_train, random_state=RANDOM_STATE)

    def ranks_from_scores(scores):
        """Return 1-based ranks: highest score gets rank 1."""
        return np.argsort(np.argsort(-scores)) + 1

    rf_ranks = ranks_from_scores(rf_imp)
    xgb_ranks = ranks_from_scores(xgb_imp)
    lda_ranks = ranks_from_scores(lda_imp)
    mi_ranks = ranks_from_scores(mi)

    avg_ranks = (rf_ranks + xgb_ranks + lda_ranks + mi_ranks) / 4.0

    # Print per-method rankings for transparency
    print('  Feature ranking details (ranks, lower is better):')
    print(f'  {"Feature":<25} {"RF":<6} {"XGB":<6} {"LDA":<6} {"MI":<6} {"AvgRank":<8}')
    for i, feat in enumerate(feature_names):
        print(f'  {feat:<25} {rf_ranks[i]:<6} {xgb_ranks[i]:<6} {lda_ranks[i]:<6} '
              f'{mi_ranks[i]:<6} {avg_ranks[i]:<8.2f}')

    ranked = sorted(zip(feature_names, avg_ranks), key=lambda x: x[1])
    return [name for name, _ in ranked]


def evaluate_subject_level(df_test, pred_col):
    subject_preds, subject_true = [], []
    for uid in df_test['user_id'].unique():
        u = df_test[df_test['user_id'] == uid]
        if u.empty:
            continue
        subject_preds.append(mode(u[pred_col], keepdims=True).mode[0])
        subject_true.append(u['label'].iloc[0])
    return subject_true, subject_preds


def evaluate_model(clf, X_train, y_train, X_test, y_test, df_test):
    clf.fit(X_train, y_train)
    t0 = time.perf_counter()
    preds = clf.predict(X_test)
    latency_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000

    w_acc = accuracy_score(y_test, preds)
    w_p, w_r, w_f, _ = precision_recall_fscore_support(y_test, preds, average='weighted', zero_division=0)

    df_test_copy = df_test.copy()
    df_test_copy['pred'] = preds
    subject_true, subject_preds = evaluate_subject_level(df_test_copy, 'pred')
    s_acc = accuracy_score(subject_true, subject_preds)
    s_p, s_r, s_f, _ = precision_recall_fscore_support(subject_true, subject_preds, average='weighted', zero_division=0)

    return {
        'window_accuracy': w_acc,
        'window_precision': w_p,
        'window_recall': w_r,
        'window_f1': w_f,
        'subject_accuracy': s_acc,
        'subject_precision': s_p,
        'subject_recall': s_r,
        'subject_f1': s_f,
        'latency_ms': latency_ms
    }


def _eval_params(params, cfg, X_train, y_train, X_test, y_test, df_test):
    kwargs = {**cfg['fixed'], **params}
    clf = cfg['model'](**kwargs)
    try:
        metrics = evaluate_model(clf, X_train, y_train, X_test, y_test, df_test)
    except Exception:
        return None
    return metrics, params


def tune_model(model_name, cfg, X_train, y_train, X_test, y_test, df_test, n_jobs=-1):
    """Tune hyperparameters using full grid search."""
    grid = list(ParameterGrid(cfg['grid']))
    results = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_eval_params)(params, cfg, X_train, y_train, X_test, y_test, df_test)
        for params in grid
    )

    best_subject_f1 = -1.0
    best_metrics = None
    best_params = None
    for res in results:
        if res is None:
            continue
        metrics, params = res
        if metrics['subject_f1'] > best_subject_f1:
            best_subject_f1 = metrics['subject_f1']
            best_metrics = metrics
            best_params = params

    return best_metrics, best_params


def train_deep_models(X_train_raw, X_test_raw, y_train, y_test, df_test):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    results = []

    if X_train.shape[1] >= 2:
        X_tr_dl = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_te_dl = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

        cnn = Sequential([
            Input(shape=(X_tr_dl.shape[1], 1)),
            Conv1D(32, min(2, X_tr_dl.shape[1]), activation='relu'), Flatten(),
            Dense(16, activation='relu'), Dropout(0.2), Dense(1, activation='sigmoid')
        ])
        cnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        cnn.fit(X_tr_dl, y_train, epochs=15, batch_size=32, verbose=0)

        t0 = time.perf_counter()
        raw_preds = cnn.predict(X_te_dl, verbose=0)
        preds = (raw_preds > 0.5).astype('int32').flatten()
        cnn_lat = ((time.perf_counter() - t0) / len(X_te_dl)) * 1000

        df_test_copy = df_test.copy()
        df_test_copy['pred_CNN'] = preds
        w_acc = accuracy_score(y_test, preds)
        w_p, w_r, w_f, _ = precision_recall_fscore_support(y_test, preds, average='weighted', zero_division=0)
        subject_true, subject_preds = evaluate_subject_level(df_test_copy, 'pred_CNN')
        s_acc = accuracy_score(subject_true, subject_preds)
        s_p, s_r, s_f, _ = precision_recall_fscore_support(subject_true, subject_preds, average='weighted', zero_division=0)
        results.append({
            'model': 'CNN', 'window_accuracy': w_acc, 'window_precision': w_p,
            'window_recall': w_r, 'window_f1': w_f, 'subject_accuracy': s_acc,
            'subject_precision': s_p, 'subject_recall': s_r, 'subject_f1': s_f,
            'latency_ms': cnn_lat, 'best_params': 'fixed_architecture'
        })

    if X_train.shape[1] >= 1:
        X_tr_dl = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_te_dl = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

        inputs = Input(shape=(X_tr_dl.shape[1], 1))
        attn = MultiHeadAttention(num_heads=2, key_dim=X_tr_dl.shape[1])(inputs, inputs)
        attn = Dropout(0.1)(attn)
        res = LayerNormalization(epsilon=1e-6)(attn + inputs)
        x = GlobalAveragePooling1D()(res)
        x = Dense(16, activation='relu')(x)
        outputs = Dense(1, activation='sigmoid')(x)
        transformer = Model(inputs=inputs, outputs=outputs)
        transformer.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        transformer.fit(X_tr_dl, y_train, epochs=15, batch_size=32, verbose=0)

        t0 = time.perf_counter()
        raw_preds = transformer.predict(X_te_dl, verbose=0)
        preds = (raw_preds > 0.5).astype('int32').flatten()
        tf_lat = ((time.perf_counter() - t0) / len(X_te_dl)) * 1000

        df_test_copy = df_test.copy()
        df_test_copy['pred_Transformer'] = preds
        w_acc = accuracy_score(y_test, preds)
        w_p, w_r, w_f, _ = precision_recall_fscore_support(y_test, preds, average='weighted', zero_division=0)
        subject_true, subject_preds = evaluate_subject_level(df_test_copy, 'pred_Transformer')
        s_acc = accuracy_score(subject_true, subject_preds)
        s_p, s_r, s_f, _ = precision_recall_fscore_support(subject_true, subject_preds, average='weighted', zero_division=0)
        results.append({
            'model': 'Transformer', 'window_accuracy': w_acc, 'window_precision': w_p,
            'window_recall': w_r, 'window_f1': w_f, 'subject_accuracy': s_acc,
            'subject_precision': s_p, 'subject_recall': s_r, 'subject_f1': s_f,
            'latency_ms': tf_lat, 'best_params': 'fixed_architecture'
        })

    return results


def main():
    parser = argparse.ArgumentParser(description='Unified pipeline: sweep + feature selection + tuning.')
    parser.add_argument('--base_dir', default='data', help='Root data folder with 0/ and 1/')
    parser.add_argument('--window_sizes', default='2.0,5.0,10.0,20.0', help='Comma-separated window sizes')
    parser.add_argument('--stroke_counts', default='2,5,10,20', help='Deprecated: no longer used, all strokes are loaded')
    parser.add_argument('--max_features', type=int, default=10, help='Maximum top-k features to test per combo')
    parser.add_argument('--staged', action='store_true', help='Use staged search: window -> features -> hyperparams (much faster)')
    parser.add_argument('--stage1_model', default='XGBoost', help='Fast baseline model for stage 1 and 2')
    parser.add_argument('--output', default='unified_pipeline_results.csv', help='Master results CSV')
    parser.add_argument('--export_best', default='best_model_export', help='Directory to export best overall model')
    args = parser.parse_args()

    window_sizes = [float(x) for x in args.window_sizes.split(',')]

    all_records = []
    if args.staged:
        # Test every traditional model as the stage1 screener
        stage1_models = list(TUNING_GRIDS.keys())
        for stage1 in stage1_models:
            print(f'\n{"#"*60}')
            print(f'Running staged pipeline with stage1 model: {stage1}')
            print('#'*60)
            args.stage1_model = stage1
            records = run_staged_pipeline(args, window_sizes)
            for r in records:
                r['stage1_model'] = stage1
            all_records.extend(records)
    else:
        all_records = run_exhaustive_pipeline(args, window_sizes)

    results_df = pd.DataFrame(all_records)
    results_df.to_csv(args.output, index=False)
    print(f'\nSaved master results to {args.output}')

    if not results_df.empty:
        best_idx = results_df['subject_f1'].idxmax()
        best = results_df.loc[best_idx]
        print('\nBest overall configuration:')
        print(best[['window_size', 'k', 'model', 'selected_features', 'stage1_model',
                    'best_params', 'subject_f1', 'window_f1', 'subject_accuracy', 'latency_ms']].to_string())

        export_best_model(args.base_dir, best, args.export_best)


def _load_and_split(base_dir, win_size):
    df_all = load_sweep_data(base_dir, win_size)
    if df_all.empty or len(df_all['label'].unique()) < 2 or len(df_all['user_id'].unique()) < 2:
        return None, None, None

    gss = GroupShuffleSplit(n_splits=1, train_size=(1 - TEST_SIZE), random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(df_all, df_all['label'], groups=df_all['user_id']))
    train_df = df_all.iloc[train_idx].reset_index(drop=True)
    test_df = df_all.iloc[test_idx].reset_index(drop=True)
    return df_all, train_df, test_df


def _eval_baseline_model(model_name, cfg, X_train, y_train, X_test, y_test, df_test):
    """Evaluate a model with default/fixed params (no tuning) for fast screening."""
    clf = cfg['model'](**cfg['fixed'])
    return evaluate_model(clf, X_train, y_train, X_test, y_test, df_test)


def run_staged_pipeline(args, window_sizes):
    """Three-stage pipeline: window -> features -> hyperparameters."""
    all_records = []
    baseline_cfg = TUNING_GRIDS[args.stage1_model]

    # --- STAGE 1: Find best window size using baseline model with all features ---
    print('\n' + '='*60)
    print('STAGE 1: Finding best window size')
    print('='*60)
    window_scores = []
    for win_size in window_sizes:
        result = _load_and_split(args.base_dir, win_size)
        if result[0] is None:
            print(f'  window={win_size}s: skipped (no data)')
            continue
        df_all, train_df, test_df = result

        X_train = train_df.drop(columns=['label', 'user_id'])
        X_test = test_df.drop(columns=['label', 'user_id'])
        y_train = train_df['label']
        y_test = test_df['label']

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        metrics = _eval_baseline_model(args.stage1_model, baseline_cfg, X_train_s, y_train, X_test_s, y_test, test_df)
        window_scores.append((win_size, metrics['subject_f1']))
        print(f'  window={win_size}s: subject_f1={metrics["subject_f1"]:.4f}')

    if not window_scores:
        raise SystemExit('No valid window sizes found.')

    best_window, best_score = max(window_scores, key=lambda x: x[1])
    print(f'\nBest window size: {best_window}s (subject_f1={best_score:.4f})')

    # --- STAGE 2: Find best feature subset on best window ---
    print('\n' + '='*60)
    print(f'STAGE 2: Finding best feature subset on window={best_window}s')
    print('='*60)
    df_all, train_df, test_df = _load_and_split(args.base_dir, best_window)
    X_train_full = train_df.drop(columns=['label', 'user_id'])
    y_train = train_df['label']
    X_test_full = test_df.drop(columns=['label', 'user_id'])
    y_test = test_df['label']

    feature_names = list(X_train_full.columns)
    ranked_features = rank_features(X_train_full, y_train, feature_names)
    print(f'  Ranked features: {ranked_features}')

    feature_scores = []
    max_k = min(args.max_features, len(ranked_features))
    for k in range(1, max_k + 1):
        selected = ranked_features[:k]
        X_train = train_df[selected]
        X_test = test_df[selected]
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        metrics = _eval_baseline_model(args.stage1_model, baseline_cfg, X_train_s, y_train, X_test_s, y_test, test_df)
        feature_scores.append((k, selected, metrics['subject_f1']))
        print(f'  top {k:2d} features: subject_f1={metrics["subject_f1"]:.4f}')

    best_k, best_features, best_feature_score = max(feature_scores, key=lambda x: x[2])
    print(f'\nBest feature subset: top {best_k} features (subject_f1={best_feature_score:.4f})')
    print(f'  Features: {best_features}')

    # --- STAGE 2b: Record full ranking for every k on the best window ---
    print('\n' + '='*60)
    print(f'STAGE 2b: Recording full feature ranking sweep on window={best_window}s')
    print('='*60)
    for k, selected, score in feature_scores:
        all_records.append({
            'window_size': best_window,
            'stroke_count': 'all',
            'k': k,
            'selected_features': ', '.join(selected),
            'model': args.stage1_model,
            'best_params': str(baseline_cfg['fixed']),
            'stage1_model': args.stage1_model,
            'window_accuracy': np.nan,
            'window_precision': np.nan,
            'window_recall': np.nan,
            'window_f1': np.nan,
            'subject_accuracy': np.nan,
            'subject_precision': np.nan,
            'subject_recall': np.nan,
            'subject_f1': score,
            'latency_ms': np.nan,
            'is_ranking_sweep': True,
        })
        print(f'  recorded top {k:2d} features (subject_f1={score:.4f})')

    # --- STAGE 3: Fine-tune all models on best window + features ---
    print('\n' + '='*60)
    print(f'STAGE 3: Fine-tuning hyperparameters on window={best_window}s, top {best_k} features')
    print('='*60)

    X_train = train_df[best_features]
    X_test = test_df[best_features]
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    for model_name, cfg in TUNING_GRIDS.items():
        metrics, params = tune_model(model_name, cfg, X_train_s, y_train, X_test_s, y_test, test_df, n_jobs=-1)
        if metrics is None:
            continue
        record = {
            'window_size': best_window,
            'stroke_count': 'all',
            'k': best_k,
            'selected_features': ', '.join(best_features),
            'model': model_name,
            'best_params': str(params),
            'stage1_model': args.stage1_model,
            'is_ranking_sweep': False,
            **metrics
        }
        all_records.append(record)
        print(f'  {model_name}: subject_f1={metrics["subject_f1"]:.4f}, params={params}')

    # Also evaluate deep models on best window/features
    deep_results = train_deep_models(X_train, X_test, y_train, y_test, test_df)
    for r in deep_results:
        r.update({
            'window_size': best_window,
            'stroke_count': 'all',
            'k': best_k,
            'selected_features': ', '.join(best_features),
            'stage1_model': args.stage1_model,
            'is_ranking_sweep': False,
        })
        all_records.append(r)
        print(f'  {r["model"]}: subject_f1={r["subject_f1"]:.4f}')

    return all_records


def run_exhaustive_pipeline(args, window_sizes):
    """Original exhaustive pipeline: every window x feature subset x model."""
    all_records = []

    for win_size in window_sizes:
        print(f'\n{"="*60}')
        print(f'Combo: window={win_size}s (all strokes)')
        print('='*60)

        result = _load_and_split(args.base_dir, win_size)
        if result[0] is None:
            print('  No data or insufficient labels/users, skipping.')
            continue
        df_all, train_df, test_df = result

        X_train_full = train_df.drop(columns=['label', 'user_id'])
        y_train = train_df['label']
        X_test_full = test_df.drop(columns=['label', 'user_id'])
        y_test = test_df['label']

        feature_names = list(X_train_full.columns)
        ranked_features = rank_features(X_train_full, y_train, feature_names)
        print(f'  Ranked features: {ranked_features}')

        max_k = min(args.max_features, len(ranked_features))
        for k in range(1, max_k + 1):
            selected = ranked_features[:k]
            print(f'\n  Testing top {k} features: {selected}')

            X_train = train_df[selected]
            X_test = test_df[selected]

            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)

            for model_name, cfg in TUNING_GRIDS.items():
                metrics, params = tune_model(model_name, cfg, X_train_s, y_train, X_test_s, y_test, test_df, n_jobs=-1)
                if metrics is None:
                    continue
                record = {
                    'window_size': win_size,
                    'stroke_count': 'all',
                    'k': k,
                    'selected_features': ', '.join(selected),
                    'model': model_name,
                    'best_params': str(params),
                    **metrics
                }
                all_records.append(record)
                print(f'    {model_name}: subject_f1={metrics["subject_f1"]:.4f}, params={params}')

            deep_results = train_deep_models(X_train, X_test, y_train, y_test, test_df)
            for r in deep_results:
                r.update({
                    'window_size': win_size,
                    'stroke_count': 'all',
                    'k': k,
                    'selected_features': ', '.join(selected)
                })
                all_records.append(r)
                print(f'    {r["model"]}: subject_f1={r["subject_f1"]:.4f}')

    return all_records


def export_best_model(base_dir, best_row, output_dir):
    print(f'\nExporting best model to {output_dir}/')
    os.makedirs(output_dir, exist_ok=True)

    df_all = load_sweep_data(base_dir, best_row['window_size'])
    features = [f.strip() for f in best_row['selected_features'].split(',')]

    X_all = df_all[features]
    y_all = df_all['label']

    scaler = StandardScaler()
    X_all_s = scaler.fit_transform(X_all)

    model_name = best_row['model']
    if model_name in TUNING_GRIDS:
        cfg = TUNING_GRIDS[model_name]
        params = eval(best_row['best_params'])
        clf = cfg['model'](**{**cfg['fixed'], **params})
        clf.fit(X_all_s, y_all)
        joblib.dump(clf, os.path.join(output_dir, 'best_model.pkl'))
        if hasattr(clf, 'save_model'):
            clf.save_model(os.path.join(output_dir, 'best_model.json'))
    else:
        print(f'  Deep model export not implemented for {model_name}')
        return

    joblib.dump(scaler, os.path.join(output_dir, 'scaler.pkl'))

    scaler_params = {
        'features': features,
        'mean': scaler.mean_.tolist(),
        'scale': scaler.scale_.tolist()
    }
    pd.DataFrame([scaler_params]).to_json(os.path.join(output_dir, 'scaler_params.json'), orient='records', lines=True)

    metadata = {
        'window_size': best_row['window_size'],
        'stroke_count': best_row['stroke_count'],
        'model': model_name,
        'features': features,
        'params': best_row['best_params'],
        'subject_f1': best_row['subject_f1'],
        'window_f1': best_row['window_f1']
    }
    pd.DataFrame([metadata]).to_json(os.path.join(output_dir, 'metadata.json'), orient='records', lines=True)
    print('  Exported best_model.pkl, best_model.json (if XGBoost), scaler.pkl, scaler_params.json, metadata.json')


if __name__ == '__main__':
    main()
