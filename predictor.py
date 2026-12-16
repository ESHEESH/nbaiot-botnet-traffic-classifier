"""Loading the saved model, validating uploaded tables, predicting and evaluating."""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_fscore_support, precision_score, recall_score,
                             roc_auc_score, roc_curve)

from common import LABEL_COL


def load_bundle(path):
    return joblib.load(path)


def macro_auc(y_true, proba):
    """One-vs-rest AUC averaged over the classes that occur in y_true."""
    aucs = []
    for k in range(proba.shape[1]):
        pos = (y_true == k)
        if 0 < pos.sum() < len(y_true):
            aucs.append(roc_auc_score(pos, proba[:, k]))
    return float(np.mean(aucs)) if aucs else float("nan")


def validate(df, bundle):
    """Check an uploaded table. Returns (X, labels, errors, warnings).

    X       : the 115 feature columns in the right order (rows with bad values removed)
    labels  : the true class of each row, or None if the file has no label column
    errors  : list of problems that make prediction impossible
    warnings: list of things the user should know about
    """
    errors, warnings = [], []
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    feats = bundle["feature_cols"]
    missing = [c for c in feats if c not in df.columns]
    if missing:
        errors.append(f"{len(missing)} of the {len(feats)} required columns are missing, "
                      f"for example: {', '.join(missing[:8])}.")
        return None, None, errors, warnings
    extra = [c for c in df.columns if c not in feats and c != LABEL_COL]
    if extra:
        warnings.append(f"{len(extra)} extra column(s) were ignored: {', '.join(extra[:6])}"
                        + (" ..." if len(extra) > 6 else ""))
    X = df[feats].apply(pd.to_numeric, errors="coerce")
    ok = np.isfinite(X.to_numpy()).all(axis=1)
    if (~ok).any():
        warnings.append(f"{int((~ok).sum())} row(s) with missing, non-numeric or infinite "
                        "values were removed.")
    X = X[ok].reset_index(drop=True)
    labels = None
    if LABEL_COL in df.columns:
        labels = df.loc[ok, LABEL_COL].astype(str).str.strip().reset_index(drop=True)
    if len(X) == 0:
        errors.append("No usable rows remain after checking the values.")
    return X, labels, errors, warnings


def predict(bundle, X):
    """Predicted class, confidence and per-class probabilities for each row of X."""
    pipe, sel, names = bundle["pipeline"], bundle["selected"], bundle["class_names"]
    proba = pipe.predict_proba(X[sel])
    idx = proba.argmax(axis=1)
    out = pd.DataFrame({"predicted": [names[i] for i in idx],
                        "confidence": proba.max(axis=1).round(4)})
    for k, n in enumerate(names):
        out[f"p_{n}"] = proba[:, k].round(4)
    return out, proba, idx


def evaluate(bundle, labels, idx, proba):
    """Compare predictions with true labels. Rows whose label the model does not know
    (for example gafgyt.tcp) are left out and counted separately."""
    names = bundle["class_names"]
    known = labels.isin(names).to_numpy()
    n_unknown = int((~known).sum())
    if known.sum() == 0:
        return None, n_unknown
    y = labels[known].map({n: i for i, n in enumerate(names)}).to_numpy()
    p, pr = idx[known], proba[known]
    present = sorted(set(y))
    benign = names.index("benign")
    isb = (y == benign)
    flagged = (p != benign)
    cm = confusion_matrix(y, p, labels=range(len(names)))
    rep = pd.DataFrame(classification_report(
        y, p, labels=present, target_names=[names[i] for i in present],
        output_dict=True, zero_division=0)).T.round(4)
    res = dict(
        n=int(known.sum()), n_unknown=n_unknown,
        accuracy=accuracy_score(y, p),
        macro_f1=f1_score(y, p, average="macro", labels=present),
        weighted_f1=f1_score(y, p, average="weighted", labels=present),
        auc=macro_auc(y, pr),
        balanced_acc=balanced_accuracy_score(y, p),
        macro_precision=precision_score(y, p, average="macro", labels=present, zero_division=0),
        macro_recall=recall_score(y, p, average="macro", labels=present, zero_division=0),
        mcc=matthews_corrcoef(y, p),
        n_errors=int((y != p).sum()),
        confidence_ok=pr.max(axis=1)[y == p], confidence_bad=pr.max(axis=1)[y != p],
        per_class=per_class_table(names, y, p),
        confusions=top_confusions(names, y, p),
        false_alarm=float(flagged[isb].mean()) if isb.any() else None,
        detected=float(flagged[~isb].mean()) if (~isb).any() else None,
        cm=cm, report=rep, y=y, pred=p)
    return res, n_unknown


def per_class_table(names, y, p):
    """Precision / recall / F1 / support for each class that occurs in y."""
    present = sorted(set(y))
    pr, rc, f1, sup = precision_recall_fscore_support(
        y, p, labels=present, zero_division=0)
    return pd.DataFrame(dict(precision=pr, recall=rc, f1=f1, support=sup),
                        index=[names[i] for i in present])


def top_confusions(names, y, p, k=8):
    """The most frequent (true class -> predicted class) mistakes."""
    wrong = pd.DataFrame({"true": [names[i] for i in y], "predicted": [names[i] for i in p]})
    wrong = wrong[wrong["true"] != wrong["predicted"]]
    if wrong.empty:
        return pd.DataFrame(columns=["true", "predicted", "rows"])
    return (wrong.value_counts().rename("rows").reset_index().head(k))


def roc_curves(y, proba, names):
    """One-vs-rest ROC curve for each class with both positives and negatives."""
    out = {}
    for k, n in enumerate(names):
        pos = (y == k)
        if 0 < pos.sum() < len(y):
            fpr, tpr, _ = roc_curve(pos, proba[:, k])
            out[n] = (fpr, tpr, roc_auc_score(pos, proba[:, k]))
    return out
