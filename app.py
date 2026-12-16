"""
IoT botnet traffic classifier - presentation app.

Run:  streamlit run app.py
"""
import glob
import os

import matplotlib   
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

from common import LABEL_COL
from predictor import evaluate, load_bundle, predict, roc_curves, validate

MODEL_PATH = os.path.join("model", "nbaiot_model.joblib")
TEAL, AMBER, NAVY, GREY, RED = "#14796D", "#F2A93B", "#0F1B2D", "#9AA7B8", "#C0392B"

st.set_page_config(page_title="IoT Botnet Traffic Classifier", page_icon="🛡️", layout="wide")
st.markdown(f"""
<style>
.block-container {{padding-top: 3.2rem; max-width: 1350px;}}
.hero {{background: {NAVY}; color: white; padding: 1.4rem 1.8rem; border-radius: 14px;
        margin-bottom: 1rem;}}
.hero h1 {{color: white; font-size: 2rem; margin: 0 0 .25rem 0; padding: 0;}}
.hero p {{color: #C9D3E0; margin: 0; font-size: 1.02rem;}}
.pill {{display:inline-block; background:{TEAL}; color:white; border-radius:999px;
        padding:.12rem .7rem; font-size:.8rem; margin: .5rem .35rem 0 0;}}
.pill.amber {{background:{AMBER}; color:{NAVY}; font-weight:600;}}
div[data-testid="stMetric"] {{background:#EAF0F6; border-radius:12px; padding:.7rem .9rem;}}
div[data-testid="stMetricLabel"] p {{font-size:.85rem; color:#55657A;}}
.verdict {{border-radius:14px; padding:1rem 1.4rem; color:white; margin:.5rem 0 1rem 0;}}
.verdict h2 {{color:white; margin:0; padding:0; font-size:1.8rem;}}
.verdict span {{opacity:.9;}}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
@st.cache_resource
def get_bundle():
    return load_bundle(MODEL_PATH)


STREAMS = {"MI_dir": "source device (MAC + IP)", "H": "source IP", "HH": "source -> destination IP",
           "HH_jit": "jitter, source -> destination IP", "HpHp": "source -> destination socket"}
WINDOWS = {"L5": "100 ms", "L3": "500 ms", "L1": "1.5 s", "L0.1": "10 s", "L0.01": "1 min"}
STATS = {"weight": "packet count", "mean": "mean packet size", "variance": "size variance",
         "std": "size std. dev.", "magnitude": "magnitude", "radius": "radius",
         "covariance": "covariance", "pcc": "correlation"}


def describe(col):
    """'MI_dir_L0.1_weight' -> 'packet count | source device (MAC + IP) | last 10 s'."""
    try:
        for s in sorted(STREAMS, key=len, reverse=True):
            if col.startswith(s + "_"):
                win, stat = col[len(s) + 1:].split("_", 1)
                return f"{STATS[stat]} | {STREAMS[s]} | last {WINDOWS[win]}"
    except Exception:
        pass
    return col


def fig_cm(cm, names, normalize, title):
    m = cm.astype(float)
    if normalize:
        m = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    top = m.max() if m.max() > 0 else 1
    for i in range(len(names)):
        for j in range(len(names)):
            v = m[i, j]
            if v == 0:
                continue
            ax.text(j, i, f"{v:.2f}" if normalize else f"{int(v)}", ha="center", va="center",
                    fontsize=8, color="white" if v > top * 0.55 else NAVY)
    ax.set_title(title, loc="left", fontsize=11, color=NAVY)
    fig.tight_layout()
    return fig


def fig_prf(per_class):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(per_class))
    w = 0.27
    for k, (col, colr) in enumerate([("precision", TEAL), ("recall", AMBER), ("f1", NAVY)]):
        ax.bar(x + (k - 1) * w, per_class[col], w, label=col.upper() if col == "f1" else col.capitalize(),
               color=colr)
    ax.set_xticks(x, per_class.index, rotation=45, ha="right")
    lo = max(0.0, min(0.9, float(per_class[["precision", "recall", "f1"]].min().min()) - 0.05))
    ax.set_ylim(lo, 1.005)
    ax.set_ylabel("score")
    ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Precision, recall and F1 for each class", loc="left", fontsize=11, color=NAVY)
    fig.tight_layout()
    return fig


def fig_roc(curves):
    fig, ax = plt.subplots(figsize=(6, 4.6))
    cmap = plt.get_cmap("tab10")
    for i, (n, (fpr, tpr, auc)) in enumerate(curves.items()):
        ax.plot(fpr, tpr, color=cmap(i), lw=1.6, label=f"{n} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color=GREY, lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(-0.01, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("One-vs-rest ROC curves (AUC in brackets)", loc="left", fontsize=11, color=NAVY)
    fig.tight_layout()
    return fig


def fig_conf(ok, bad):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bins = np.linspace(0.1, 1, 19)
    ax.hist(ok, bins=bins, color=TEAL, alpha=.9, label=f"correct ({len(ok):,})")
    if len(bad):
        ax.hist(bad, bins=bins, color=RED, alpha=.85, label=f"wrong ({len(bad):,})")
    ax.set_yscale("log")
    ax.set_xlabel("model confidence (highest class probability)")
    ax.set_ylabel("rows (log scale)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Confidence of correct and wrong predictions", loc="left", fontsize=11, color=NAVY)
    fig.tight_layout()
    return fig


def fig_importance(imp, n=15):
    top = imp.sort_values(ascending=False).head(n)[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.barh(top.index, top.values, color=TEAL)
    for i, v in enumerate(top.values):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8, color=NAVY)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("importance (share of the forest's decisions)")
    ax.set_title(f"Top {n} features", loc="left", fontsize=11, color=NAVY)
    fig.tight_layout()
    return fig


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------------ load model
if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found: {MODEL_PATH}. Run `python train_and_save.py` first.")
    st.stop()
bundle = get_bundle()
names = bundle["class_names"]
S, M = bundle["settings"], bundle["metrics"]
TU = bundle.get("tuning")
if sklearn.__version__ != bundle.get("sklearn_version"):
    st.warning(f"The model was saved with scikit-learn {bundle.get('sklearn_version')} but "
               f"this is {sklearn.__version__}. If predictions fail, retrain with "
               "`python train_and_save.py`.")

# ------------------------------------------------------------------ header + sidebar
final_pill = '<span class="pill amber">Hyperparameter-tuned model</span>'
st.markdown(f"""<div class="hero"><h1>IoT botnet traffic classifier</h1>
<p>Random Forest that labels network-traffic statistics as benign or one of
{len(names) - 1} Mirai / BASHLITE attack types (N-BaIoT).</p>
{final_pill}<span class="pill">{len(names)} classes</span>
<span class="pill">{len(bundle['selected'])} features</span>
<span class="pill">trained on Device {S['train_device']}</span></div>""",
            unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Test a file", "One row at a time", "Model insights"])


# ------------------------------------------------------------------ Test a file
def results_view(res, out, labels):
    # headline metrics, compared with the training-device test
    d = lambda k: f"{res[k] - M[k]:+.4f}" if k in M else None
    c = st.columns(4)
    c[0].metric("Accuracy", f"{res['accuracy']:.4f}", d("accuracy"))
    c[1].metric("Macro F1", f"{res['macro_f1']:.4f}", d("macro_f1"))
    c[2].metric("AUC (one-vs-rest)", f"{res['auc']:.4f}", d("auc"))
    c[3].metric("Rows scored", f"{res['n']:,}", f"{res['n_errors']:,} wrong", delta_color="off")
    c = st.columns(6)
    c[0].metric("Weighted F1", f"{res['weighted_f1']:.4f}")
    c[1].metric("Balanced accuracy", f"{res['balanced_acc']:.4f}")
    c[2].metric("Macro precision", f"{res['macro_precision']:.4f}")
    c[3].metric("Macro recall", f"{res['macro_recall']:.4f}")
    c[4].metric("Matthews corr.", f"{res['mcc']:.4f}")
    if res["false_alarm"] is not None:
        c[5].metric("False alarm rate", f"{res['false_alarm']:.2%}",
                    help="Share of benign rows wrongly flagged as an attack.")
    c = st.columns(2)
    if res["detected"] is not None:
        c[0].metric("Attack detection rate", f"{res['detected']:.2%}",
                    help="Share of attack rows flagged as some attack (right type or not).")
    if res["n_unknown"]:
        st.warning(f"{res['n_unknown']} row(s) have a label the model does not know (for "
                   "example gafgyt.tcp) and were left out of these scores.")

    left, right = st.columns(2)
    with left:
        norm = st.toggle("Show proportions instead of counts", value=True, key="cm_norm")
        show_fig(fig_cm(res["cm"], names, norm,
                        "Confusion matrix" + (" (each row sums to 1)" if norm else " (row counts)")))
    with right:
        show_fig(fig_prf(res["per_class"]))
    left, right = st.columns(2)
    with left:
        curves = roc_curves(res["y"], res["proba"], names)
        if curves:
            show_fig(fig_roc(curves))
    with right:
        show_fig(fig_conf(res["confidence_ok"], res["confidence_bad"]))

    st.subheader("Where it goes wrong")
    if len(res["confusions"]):
        st.dataframe(res["confusions"].rename(columns={"rows": "rows affected"}),
                     hide_index=True)
    else:
        st.success("No mistakes in this file.")
    with st.expander("Full per-class report"):
        st.dataframe(res["report"])


with tab1:
    local = sorted(glob.glob(os.path.join("tests", "*.csv")))
    raw, srcname = None, None
    up = st.file_uploader("CSV file", type=["csv"], key="file_up")
    if up is not None:
        try:
            raw, srcname = pd.read_csv(up), up.name
        except Exception as e:
            st.error(f"Could not read the file as CSV: {e}")

    if raw is not None:
        st.session_state["last_upload"] = raw
        st.session_state["last_name"] = srcname
        X, labels, errors, warns = validate(raw, bundle)
        for w in warns:
            st.warning(w)
        for e in errors:
            st.error(e)
        if not errors:
            out, proba, idx = predict(bundle, X)
            st.success(f"**{srcname}**: {len(X):,} rows checked and predicted.")
            if labels is not None:
                res, _ = evaluate(bundle, labels, idx, proba)
                if res is None:
                    st.error("None of the labels in the file match the model's classes: "
                             + ", ".join(names))
                else:
                    # probabilities of the scored rows, for the ROC curves
                    res["proba"] = proba[labels.isin(names).to_numpy()]
                    results_view(res, out, labels)
            else:
                share = out["predicted"].value_counts()
                atk = 1 - (out["predicted"] == "benign").mean()
                c = st.columns(3)
                c[0].metric("Rows", f"{len(out):,}")
                c[1].metric("Flagged as attack", f"{atk:.1%}")
                c[2].metric("Mean confidence", f"{out['confidence'].mean():.1%}")
                st.info("No `traffic_type` column, so no accuracy scores.")
                st.bar_chart(share, color=TEAL)
            table = out.copy()
            if labels is not None:
                table.insert(0, "true", labels.values)
                table.insert(2, "correct", table["true"] == table["predicted"])
            st.subheader("Row-by-row predictions")
            st.dataframe(table.head(1000))
            st.download_button("Download all predictions (CSV)",
                               table.to_csv(index=False).encode(), "predictions.csv",
                               "text/csv")

# ------------------------------------------------------------------ one row at a time
with tab2:
    opts = (["Last file from the first tab"] if "last_upload" in st.session_state else []) + local
    if not opts:
        st.info("Upload a file in the first tab, or run `make_test_files.py` to create "
                "files in the `tests` folder.")
    else:
        c1, c2 = st.columns(2)
        pick = c1.selectbox("Rows from", opts, format_func=os.path.basename, key="row_src_sel")
        df = (st.session_state["last_upload"] if pick.startswith("Last file")
              else pd.read_csv(pick))
        X, labels, errors, warns = validate(df, bundle)
        for e in errors:
            st.error(e)
        if not errors:
            pool = np.arange(len(X))
            if labels is not None:
                cls = c2.selectbox("Draw a row of class", ["any"] + sorted(labels.unique()))
                if cls != "any":
                    pool = np.flatnonzero((labels == cls).to_numpy())
            if st.button("Draw a random row", type="primary") or "row_i" not in st.session_state \
                    or st.session_state.get("row_key") != (pick, len(pool)):
                st.session_state["row_i"] = int(np.random.choice(pool))
                st.session_state["row_key"] = (pick, len(pool))
            i = min(st.session_state["row_i"], len(X) - 1)
            out, proba, idx = predict(bundle, X.iloc[[i]].reset_index(drop=True))
            pred_name, conf = out.loc[0, "predicted"], out.loc[0, "confidence"]
            attack = pred_name != "benign"
            st.markdown(
                f'<div class="verdict" style="background:{RED if attack else TEAL}">'
                f'<span>{"ATTACK DETECTED" if attack else "NORMAL TRAFFIC"}</span>'
                f'<h2>{pred_name}</h2><span>confidence {conf:.1%}  |  row {i}</span></div>',
                unsafe_allow_html=True)
            if labels is not None:
                true = labels.iloc[i]
                (st.success if true == pred_name else st.error)(
                    f"True class: **{true}**  ->  {'correct' if true == pred_name else 'WRONG'}")
            p = pd.Series(proba[0], index=names).sort_values()
            fig, ax = plt.subplots(figsize=(7, 3.8))
            ax.barh(p.index, p.values, color=[RED if n == pred_name and attack else TEAL
                                              if n == pred_name else GREY for n in p.index])
            ax.set_xlim(0, 1)
            ax.set_xlabel("probability")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title("What the model thinks, class by class", loc="left", fontsize=11,
                         color=NAVY)
            fig.tight_layout()
            cc1, cc2 = st.columns([3, 2])
            with cc1:
                show_fig(fig)
            with cc2:
                top2 = p.sort_values(ascending=False).head(3)
                st.write("**Top 3 candidates**")
                for n, v in top2.items():
                    st.write(f"- {n}: {v:.1%}")
                imp = pd.Series(bundle.get("importances", {}))
            with st.expander("Feature values the model used for this row"):
                vals = X.iloc[i][bundle["selected"]]
                tbl = pd.DataFrame({"value": vals, "meaning": [describe(c) for c in vals.index]})
                if len(imp):
                    tbl["importance"] = imp.reindex(tbl.index).round(4)
                    tbl = tbl.sort_values("importance", ascending=False)
                st.dataframe(tbl)

# ------------------------------------------------------------------ model insights
with tab3:
    ho = bundle.get("holdout")
    st.subheader("Which features matter most")
    imp = pd.Series(bundle.get("importances", {}))
    if len(imp):
        a, b = st.columns([3, 2])
        with a:
            show_fig(fig_importance(imp))
        with b:
            top = imp.sort_values(ascending=False).head(8)
            st.dataframe(pd.DataFrame({"importance": top.round(4),
                                       "meaning": [describe(c) for c in top.index]}))
    else:
        st.info("Feature importance is not in this model file. Retrain with "
                "`python train_and_save.py`.")

    st.subheader("Hyperparameter tuning")
    if TU:
        a, b = st.columns([2, 3])
        with a:
            st.write("**Best settings (randomized search, cross-validation)**")
            bp = {k: (v if v is None or isinstance(v, str) else
                      (int(v) if float(v).is_integer() else v)) for k, v in TU["best_params"].items()}
            st.dataframe(pd.Series(bp, name="value").astype(str))
            st.caption(f"{TU['n_iter']} combinations x {TU['folds']}-fold CV, best CV macro F1 "
                       f"{TU['best_cv_f1']:.4f}")
        with b:
            st.write("**All combinations tried**")
            st.dataframe(pd.DataFrame(TU["table"]).astype(str), hide_index=True)
    else:
        st.info("No tuning record in this model file. Re-run `python train_and_save.py`.")

    if ho is not None:
        st.subheader(f"Held-out test on the training device ({len(ho['y']):,} rows)")
        from predictor import per_class_table
        y, pr = ho["y"].astype(int), ho["proba"]
        pc = per_class_table(names, y, pr.argmax(axis=1))
        from sklearn.metrics import confusion_matrix
        a, b = st.columns(2)
        with a:
            show_fig(fig_cm(confusion_matrix(y, pr.argmax(axis=1), labels=range(len(names))),
                            names, True, "Confusion matrix (each row sums to 1)"))
        with b:
            show_fig(fig_prf(pc))
