"""
Train the baseline Random Forest, tune it with randomized search + cross-validation, and
save the TUNED model (the final model) with everything the app needs in one file:
model/nbaiot_model.joblib   (correlation threshold 0.75, N-BaIoT Device 1)

Run:  python train_and_save.py            (put the 1.*.csv files in DATA_DIR first)
"""
import argparse
import os
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from common import EXCLUDE_CLASSES, LABEL_COL, load_device
from predictor import macro_auc
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

# ---------------------------- SETTINGS ----------------------------
DATA_DIR = "."
DEVICE = 1
ROWS_PER_CLASS = 25_000
CORR_THRESHOLD = 0.75
TEST_SIZE = 0.2
SEED = 42
OUT_PATH = os.path.join("model", "nbaiot_model.joblib")
TUNE_ROWS = 10_000     # training rows used inside the search (keeps it fast)
TUNE_ITER = 8          # random parameter combinations tried
TUNE_FOLDS = 3
# ------------------------------------------------------------------

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=DATA_DIR)
ap.add_argument("--rows-per-class", type=int, default=ROWS_PER_CLASS)
ap.add_argument("--out", default=OUT_PATH)
ap.add_argument("--no-tune", action="store_true", help="deploy the baseline instead")
args = ap.parse_args()

print(f"Loading Device {DEVICE} ...")
data = load_device(args.data_dir, DEVICE, args.rows_per_class, SEED)
feature_cols = [c for c in data.columns if c != LABEL_COL]
data = data.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
amb = data.duplicated(subset=feature_cols, keep=False)
print(f"Rows identical across classes (removed): {int(amb.sum())}")
data = data[~amb].reset_index(drop=True)

le = LabelEncoder().fit(data[LABEL_COL])
class_names = list(le.classes_)
y = le.transform(data[LABEL_COL])
X_tr, X_te, y_tr, y_te = train_test_split(data[feature_cols], y, test_size=TEST_SIZE,
                                          stratify=y, random_state=SEED)

const = [c for c in feature_cols if X_tr[c].nunique() <= 1]
kept = [c for c in feature_cols if c not in const]
corr = X_tr[kept].corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
drop = [c for c in upper.columns if (upper[c] > CORR_THRESHOLD).any()]
selected = [c for c in kept if c not in drop]
print(f"Features: {len(feature_cols)} -> {len(selected)} "
      f"(constant {len(const)}, correlated > {CORR_THRESHOLD}: {len(drop)})")

def make_pipe(**rf):
    base = dict(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=SEED)
    base.update(rf)
    return Pipeline([("scale", StandardScaler()), ("rf", RandomForestClassifier(**base))])


def score(pipe):
    proba = pipe.predict_proba(X_te[selected])
    pred = proba.argmax(axis=1)
    return proba, dict(accuracy=float(accuracy_score(y_te, pred)),
                       macro_f1=float(f1_score(y_te, pred, average="macro")),
                       auc=macro_auc(y_te, proba), n_test=int(len(y_te)))


def show(tag, m):
    print(f"{tag}:", {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})


# ---- A. baseline -------------------------------------------------------------------
base = make_pipe()
t0 = time.time()
base.fit(X_tr[selected], y_tr)
base_time = time.time() - t0
base_proba, base_m = score(base)
base_m["fit_seconds"] = round(base_time, 1)
show("Baseline held-out", base_m)

# ---- D. hyperparameter tuning --------------------------------------------------------
tuning = None
final, final_proba, final_m, final_name = base, base_proba, base_m, "baseline"
if not args.no_tune:
    space = {"rf__n_estimators": [100, 200, 300],
             "rf__max_depth": [None, 10, 20, 30],
             "rf__min_samples_leaf": [1, 2, 5],
             "rf__max_features": ["sqrt", 0.3, 0.5]}
    n_sub = min(TUNE_ROWS, len(X_tr))
    sub = np.random.RandomState(SEED).choice(len(X_tr), n_sub, replace=False)
    search = RandomizedSearchCV(
        make_pipe(), space, n_iter=TUNE_ITER, scoring="f1_macro",
        cv=StratifiedKFold(TUNE_FOLDS, shuffle=True, random_state=SEED),
        random_state=SEED, n_jobs=1, refit=False)
    print(f"Tuning: {TUNE_ITER} combinations x {TUNE_FOLDS} folds on {n_sub:,} training rows ...")
    t0 = time.time()
    search.fit(X_tr[selected].iloc[sub], y_tr[sub])
    best = {k.replace("rf__", ""): v for k, v in search.best_params_.items()}
    print(f"Best parameters: {best}  (CV macro F1 {search.best_score_:.4f}, "
          f"{time.time() - t0:.0f}s)")
    cvr = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    table = [dict(rank=int(r.rank_test_score),
                  **{k.replace("rf__", ""): (str(v) if v is None else v)
                     for k, v in r.params.items()},
                  cv_macro_f1=round(float(r.mean_test_score), 4),
                  cv_std=round(float(r.std_test_score), 4)) for r in cvr.itertuples()]
    final = make_pipe(**best)
    t0 = time.time()
    final.fit(X_tr[selected], y_tr)          # refit on the whole training split
    tune_time = time.time() - t0
    final_proba, final_m = score(final)
    final_m["fit_seconds"] = round(tune_time, 1)
    final_name = "tuned"
    show("Tuned held-out", final_m)
    tuning = dict(best_params=best, best_cv_f1=float(search.best_score_), space=space,
                  n_iter=TUNE_ITER, folds=TUNE_FOLDS, tune_rows=int(n_sub), table=table)

pred = final_proba.argmax(axis=1)
pr, rc, f1c, sup = precision_recall_fscore_support(y_te, pred, labels=range(len(class_names)),
                                                   zero_division=0)
rf = final.named_steps["rf"]
bundle = dict(
    pipeline=final, feature_cols=feature_cols, selected=selected, class_names=class_names,
    metrics=final_m, baseline_metrics=base_m, tuning=tuning,
    importances=dict(zip(selected, rf.feature_importances_.astype(float))),
    per_class=pd.DataFrame(dict(precision=pr, recall=rc, f1=f1c, support=sup),
                           index=class_names),
    holdout=dict(y=y_te.astype("int16"), proba=final_proba.astype("float32")),
    settings=dict(
        model=(f"Random Forest, hyperparameter-tuned ({rf.n_estimators} trees, max depth "
               f"{rf.max_depth}, min leaf {rf.min_samples_leaf}, max features {rf.max_features})"
               if tuning else "Random Forest, baseline (100 trees, balanced)"),
        final=final_name, corr_threshold=CORR_THRESHOLD, rows_per_class=args.rows_per_class,
        train_device=DEVICE, excluded=EXCLUDE_CLASSES, seed=SEED,
        n_train=int(len(y_tr))),
    sklearn_version=sklearn.__version__)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
joblib.dump(bundle, args.out, compress=3)
print(f"Saved {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)  [final model: {final_name}]")
