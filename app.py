"""PhishGuard AI - Streamlit web app.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import html
import io
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from phishguard import __version__
from phishguard.data import load_dataset_with_report
from phishguard.model import MODEL_PATH, PhishGuardModel, load_metrics, train_and_save

st.set_page_config(
    page_title="PhishGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1200px;}
.pg-hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
    border-radius: 18px; padding: 28px 34px; color: #fff; margin-bottom: 18px;
    box-shadow: 0 8px 28px rgba(30, 58, 138, .25);
}
.pg-hero h1 {margin: 0; font-size: 2.1rem; letter-spacing: -0.5px; color: #fff;}
.pg-hero p  {margin: 6px 0 0 0; opacity: .86; font-size: 1.02rem;}
.pg-badge {
    display: inline-block; background: rgba(255,255,255,.14); border-radius: 999px;
    padding: 3px 12px; font-size: .78rem; margin-top: 12px; margin-right: 6px;
}
.pg-card {
    border-radius: 16px; padding: 22px 26px; border: 1px solid transparent; margin: 8px 0 14px 0;
}
.pg-safe    {background: #ecfdf5; border-color: #6ee7b7; color: #064e3b;}
.pg-phish   {background: #fef2f2; border-color: #fca5a5; color: #7f1d1d;}
.pg-caution {background: #fffbeb; border-color: #fcd34d; color: #78350f;}
.pg-card h2 {margin: 0 0 4px 0; font-size: 1.6rem;}
.pg-card .pg-url {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .88rem;
    word-break: break-all; opacity: .85;
}
.pg-finding {
    padding: 9px 14px; border-radius: 10px; margin: 6px 0; font-size: .93rem;
    border-left: 5px solid; background: rgba(120,120,120,.07);
}
.pg-high   {border-color: #dc2626;}
.pg-medium {border-color: #f59e0b;}
.pg-low    {border-color: #3b82f6;}
.pg-good   {border-color: #16a34a;}
.pg-tag {font-weight: 700; font-size: .72rem; letter-spacing: .6px; margin-right: 8px;}
.pg-footer {text-align: center; opacity: .55; font-size: .8rem; margin-top: 34px;}
div[data-testid="stMetric"] {
    background: rgba(120,120,120,.07); border-radius: 12px; padding: 12px 16px;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

EXAMPLES = {
    "Safe: GitHub": "https://github.com/scikit-learn/scikit-learn",
    "Safe: Wikipedia": "https://en.wikipedia.org/wiki/Machine_learning",
    "Phish: brand + hyphens": "http://paypal-secure-login.xyz/verify-account",
    "Phish: IP address": "http://192.168.10.5:8080/login.php",
    "Phish: @ trick": "http://www.google.com@x7qk2mzp.top/signin",
    "Phish: sub-domain": "https://apple.id.confirm-account.gq/auth/session/validate",
}
SEV_LABEL = {"high": "HIGH", "medium": "MEDIUM", "low": "NOTE", "good": "OK"}


# --------------------------------------------------------------------------
# Model loading (auto-trains on first run if no model file exists)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_model() -> PhishGuardModel:
    if not MODEL_PATH.exists():
        with st.spinner("First run: training on the URL-Phish dataset (a few minutes)..."):
            _df, _rep = load_dataset_with_report()
            train_and_save(_df, verbose=False, dataset_report=_rep)
    return PhishGuardModel.load()


@st.cache_data(show_spinner=False)
def get_metrics():
    return load_metrics()


model = get_model()
metrics = get_metrics()

if "history" not in st.session_state:
    st.session_state.history = []
if "url_input" not in st.session_state:
    st.session_state.url_input = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None


def _set_example(url: str) -> None:
    st.session_state.url_input = url


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ PhishGuard AI")
    st.caption(f"Version {__version__}")
    threshold = st.slider(
        "Phishing threshold", 0.10, 0.90, 0.50, 0.05,
        help="A URL is labelled Phishing when its probability is at or above this value. "
             "Lower = more cautious (catches more, more false alarms).")
    st.divider()
    st.markdown("**Try an example**")
    for label, url in EXAMPLES.items():
        st.button(label, key=f"ex_{label}", on_click=_set_example, args=(url,), width="stretch")
    st.divider()
    if metrics:
        st.markdown("**Active model**")
        st.write(metrics["best_model"])
        st.caption(f"Test accuracy {metrics['accuracy']:.1%} · F1 {metrics['f1']:.1%}")
    st.caption("URLs are analysed as text only. PhishGuard never opens or contacts the link.")

# --------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="pg-hero">
      <h1>🛡️ PhishGuard AI</h1>
      <p>Paste any website link and find out in a moment whether it looks Safe or Phishing.</p>
      <span class="pg-badge">Machine Learning</span>
      <span class="pg-badge">28 URL features</span>
      <span class="pg-badge">Explainable results</span>
      <span class="pg-badge">Never visits the link</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Helpers for rendering
# --------------------------------------------------------------------------
def risk_gauge(prob: float, threshold: float) -> go.Figure:
    color = "#16a34a" if prob < threshold * 0.6 else ("#f59e0b" if prob < threshold else "#dc2626")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 44}},
        title={"text": "Phishing probability", "font": {"size": 15}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": color, "thickness": 0.28},
            "steps": [
                {"range": [0, threshold * 60], "color": "rgba(22,163,74,.18)"},
                {"range": [threshold * 60, threshold * 100], "color": "rgba(245,158,11,.20)"},
                {"range": [threshold * 100, 100], "color": "rgba(220,38,38,.18)"},
            ],
            "threshold": {"line": {"color": "#111827", "width": 3}, "thickness": 0.8,
                          "value": threshold * 100},
        },
    ))
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", font={"family": "sans-serif"})
    return fig


def render_result(res: dict, threshold: float) -> None:
    prob = res["phishing_probability"]
    is_phish = prob >= threshold
    if is_phish:
        css, icon, title = "pg-phish", "🚨", "Phishing detected"
        sub = "Do not enter passwords, card numbers or personal data on this site."
    elif prob >= threshold * 0.6:
        css, icon, title = "pg-caution", "⚠️", "Looks Safe, but be careful"
        sub = "Some signals are borderline. Double-check the address before logging in."
    else:
        css, icon, title = "pg-safe", "✅", "Looks Safe"
        sub = "No strong phishing signals were found in the structure of this URL."

    left, right = st.columns([1.35, 1])
    with left:
        st.markdown(
            f'<div class="pg-card {css}"><h2>{icon} {title}</h2>'
            f"<div>{html.escape(sub)}</div><br>"
            f'<div class="pg-url">{html.escape(res["url"])}</div></div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Verdict", "Phishing" if is_phish else "Safe")
        c2.metric("Phishing score", f"{prob:.1%}")
        c3.metric("Safe score", f"{1 - prob:.1%}")
    with right:
        st.plotly_chart(risk_gauge(prob, threshold), width="stretch", key=f"gauge_{res['url']}_{threshold}")

    st.markdown("#### Why this verdict?")
    order = {"high": 0, "medium": 1, "low": 2, "good": 3}
    for sev, msg in sorted(res["findings"], key=lambda x: order[x[0]]):
        st.markdown(
            f'<div class="pg-finding pg-{sev}"><span class="pg-tag">{SEV_LABEL[sev]}</span>'
            f"{html.escape(msg)}</div>",
            unsafe_allow_html=True,
        )
    st.caption("These findings explain common warning signs. The final verdict comes from the "
               "trained model, which weighs all 28 features together.")

    with st.expander("View extracted features"):
        feat_df = pd.DataFrame({"feature": list(res["features"].keys()),
                                "value": [round(v, 4) for v in res["features"].values()]})
        st.dataframe(feat_df, width="stretch", hide_index=True)


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
tab_scan, tab_batch, tab_insights, tab_about = st.tabs(
    ["🔍 Scan a URL", "📄 Batch scan", "📊 Model insights", "ℹ️ How it works"])

# ---- Single scan ----------------------------------------------------------
with tab_scan:
    with st.form("scan_form", clear_on_submit=False):
        url = st.text_input(
            "Website URL", key="url_input",
            placeholder="https://example.com/login",
            help="Include the full link. The scheme (http/https) is optional.")
        submitted = st.form_submit_button("Analyze URL", type="primary", width="stretch")

    if submitted:
        if not url.strip():
            st.warning("Please enter a URL to analyse.")
            st.session_state.last_result = None
        else:
            res = model.predict(url.strip(), threshold)
            st.session_state.last_result = res
            st.session_state.history.insert(0, {
                "time": datetime.now().strftime("%H:%M:%S"),
                "url": res["url"],
                "verdict": res["label"],
                "phishing_probability": round(res["phishing_probability"], 4),
            })
            st.session_state.history = st.session_state.history[:50]

    if st.session_state.last_result:
        render_result(st.session_state.last_result, threshold)
    else:
        st.info("Enter a link above (or pick an example from the sidebar) and press **Analyze URL**.")

    if st.session_state.history:
        st.markdown("#### Recent scans")
        hist = pd.DataFrame(st.session_state.history)
        st.dataframe(hist, width="stretch", hide_index=True)
        hc1, hc2 = st.columns([1, 5])
        hc1.download_button("Download CSV", df_to_csv_bytes(hist), "phishguard_history.csv",
                            "text/csv", key="dl_history")
        if hc2.button("Clear history"):
            st.session_state.history = []
            st.session_state.last_result = None
            st.rerun()

# ---- Batch scan -----------------------------------------------------------
with tab_batch:
    st.markdown("Scan many links at once: paste one URL per line, or upload a CSV file with a `url` column.")
    bc1, bc2 = st.columns(2)
    pasted = bc1.text_area("Paste URLs (one per line)", height=180, key="batch_text",
                           placeholder="https://github.com\nhttp://secure-paypal-login.xyz/verify")
    upload = bc2.file_uploader("...or upload a CSV", type=["csv"], key="batch_file")

    if st.button("Scan all", type="primary", key="batch_go"):
        urls = [line.strip() for line in pasted.splitlines() if line.strip()]
        if upload is not None:
            try:
                up_df = pd.read_csv(upload)
                col = next((c for c in up_df.columns if c.lower().strip() == "url"), up_df.columns[0])
                urls += up_df[col].dropna().astype(str).str.strip().tolist()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read the CSV: {exc}")
        urls = list(dict.fromkeys(u for u in urls if u))
        if not urls:
            st.warning("Add at least one URL first.")
        elif len(urls) > 5000:
            st.error("Please scan at most 5,000 URLs at a time.")
        else:
            out = model.predict_many(urls, threshold)
            st.session_state.batch_out = out

    out = st.session_state.get("batch_out")
    if out is not None and len(out):
        n_phish = int((out["verdict"] == "Phishing").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("URLs scanned", len(out))
        m2.metric("Phishing", n_phish)
        m3.metric("Safe", len(out) - n_phish)
        shown = out.sort_values("phishing_probability", ascending=False).reset_index(drop=True)
        st.dataframe(
            shown, width="stretch", hide_index=True,
            column_config={"phishing_probability": st.column_config.ProgressColumn(
                "Phishing probability", min_value=0.0, max_value=1.0, format="%.2f")})
        st.download_button("Download results (CSV)", df_to_csv_bytes(shown),
                           "phishguard_batch_results.csv", "text/csv", key="dl_batch")

# ---- Model insights -------------------------------------------------------
with tab_insights:
    if not metrics:
        st.warning("No metrics found. Run `python train.py` to generate them.")
    else:
        ds = metrics.get("dataset", {})
        split = metrics.get("split", {})
        tcb = metrics.get("test_class_balance")
        st.markdown(f"**Selected model:** {metrics['best_model']} · trained on "
                    f"{metrics['n_train']:,} URLs · evaluated on {metrics['n_test']:,} held-out URLs "
                    f"from the real URL-Phish dataset")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        k2.metric("Precision", f"{metrics['precision']:.2%}")
        k3.metric("Recall", f"{metrics['recall']:.2%}")
        k4.metric("F1 score", f"{metrics['f1']:.2%}")
        k5.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")
        if "majority_class_baseline_accuracy" in metrics:
            st.caption(
                f"The test set is imbalanced"
                + (f" ({tcb['safe']:,} safe / {tcb['phishing']:,} phishing)" if tcb else "")
                + f", so a model that always answers \"Safe\" would already score "
                  f"{metrics['majority_class_baseline_accuracy']:.1%} accuracy. "
                  "Look at precision, recall and F1 for the phishing class, not accuracy alone.")

        all_models = metrics.get("models", {})
        cc1, cc2 = st.columns(2)
        view = cc1.selectbox("Confusion matrix for model", list(all_models) or [metrics["best_model"]],
                             index=(list(all_models).index(metrics["best_model"]) if all_models else 0),
                             key="cm_model")
        cm = all_models[view]["confusion_matrix"] if all_models else metrics["confusion_matrix"]
        fig_cm = go.Figure(go.Heatmap(
            z=cm, x=["Pred Safe", "Pred Phishing"], y=["True Safe", "True Phishing"],
            text=cm, texttemplate="%{text}", colorscale="Blues", showscale=False))
        fig_cm.update_layout(title=f"Confusion matrix: {view} (test set)", height=340,
                             margin=dict(l=10, r=10, t=50, b=10), yaxis_autorange="reversed")
        cc1.plotly_chart(fig_cm, width="stretch", key="cm")

        fig_roc = go.Figure()
        palette = {"Logistic Regression": "#9ca3af", "Random Forest": "#2563eb",
                   "Gradient Boosting": "#f59e0b"}
        if all_models:
            for name, r in all_models.items():
                fig_roc.add_trace(go.Scatter(
                    x=r["roc_curve"]["fpr"], y=r["roc_curve"]["tpr"], mode="lines",
                    name=f"{name} (AUC {r['roc_auc']:.3f})",
                    line=dict(color=palette.get(name, "#2563eb"), width=4 if name == metrics["best_model"] else 2)))
        else:
            roc = metrics["roc_curve"]
            fig_roc.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name="Model",
                                         line=dict(color="#2563eb", width=3)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                     line=dict(color="#d1d5db", dash="dash")))
        fig_roc.update_layout(title="ROC curves (test set)", height=340,
                              xaxis_title="False positive rate", yaxis_title="True positive rate",
                              margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.25))
        cc2.plotly_chart(fig_roc, width="stretch", key="roc")

        st.markdown("#### Model comparison")
        comp = pd.DataFrame(metrics["model_comparison"])
        if "test_f1" in comp.columns:
            comp = comp.rename(columns={
                "model": "Model", "cv_f1_mean": "CV F1 (train, mean)", "cv_f1_std": "CV F1 std",
                "test_accuracy": "Test accuracy", "test_precision": "Test precision",
                "test_recall": "Test recall", "test_f1": "Test F1", "test_roc_auc": "Test ROC AUC",
                "seconds": "Seconds"})
        else:
            comp = comp.rename(columns={"model": "Model", "cv_f1_mean": "CV F1 (mean)",
                                        "cv_f1_std": "Std", "seconds": "Seconds"})
        st.dataframe(comp.round(4), width="stretch", hide_index=True)
        st.caption(metrics.get("selection_rule", "")
                   and f"The deployed model is chosen by: {metrics['selection_rule']}. "
                       "The test set is never used to choose it.")

        top = metrics["feature_importance"][:12][::-1]
        fig_fi = go.Figure(go.Bar(x=[d["importance"] for d in top], y=[d["feature"] for d in top],
                                  orientation="h", marker_color="#2563eb"))
        fig_fi.update_layout(title="Top features driving predictions", height=420,
                             margin=dict(l=10, r=10, t=50, b=10), xaxis_title="Importance")
        st.plotly_chart(fig_fi, width="stretch", key="fi")

        if split:
            st.markdown("#### Leakage controls and dataset")
            dcol1, dcol2 = st.columns(2)
            dcol1.markdown(
                f"- **Split:** {split['method']}\n"
                f"- **Train / test domains:** {split['train_groups']:,} / {split['test_groups']:,}\n"
                f"- **Domains in both sets:** {split['domains_in_both_train_and_test']}\n"
                f"- **URLs in both sets:** {split['urls_in_both_train_and_test']}\n"
                f"- **Scaling:** fitted inside the pipeline on training data only\n"
                f"- **Features:** recomputed from the raw URL for both training and prediction")
            if ds.get("rows_in_file"):
                dcol2.markdown(
                    f"- **Rows in `{ds.get('source_file', 'dataset')}`:** {ds['rows_in_file']:,}\n"
                    f"- **Exact duplicates removed:** {ds['exact_duplicate_urls_removed']:,}\n"
                    f"- **Conflicting-label URLs removed:** {ds['urls_with_conflicting_labels']:,}\n"
                    f"- **Clean URLs used:** {ds['rows_final']:,} "
                    f"({ds['n_safe']:,} safe, {ds['n_phishing']:,} phishing)")

        slices = metrics.get("robustness_slices")
        if slices:
            st.markdown("#### Harder test slices (selected model)")
            names = {"deep_links_only": "Excluding bare homepages", "no_www_prefix": "Excluding `www.` URLs"}
            rows = [{"Slice": names.get(k, k), "URLs": v["n"], "Phishing": v["n_phishing"],
                     "Accuracy": v["accuracy"], "Precision": v["precision"],
                     "Recall": v["recall"], "F1": v["f1"]} for k, v in slices.items()]
            st.dataframe(pd.DataFrame(rows).round(4), width="stretch", hide_index=True)

        sc = metrics.get("dataset_shortcut_stats")
        if sc:
            st.markdown("#### Dataset collection artefacts")
            st.dataframe(pd.DataFrame({
                "Trait": ["Uses https", "Starts with www.", "Ends with /", "Bare homepage"],
                "Safe URLs": [f"{sc['safe'][k]:.1%}" for k in ("https", "www_prefix", "ends_with_slash", "homepage_only")],
                "Phishing URLs": [f"{sc['phishing'][k]:.1%}" for k in ("https", "www_prefix", "ends_with_slash", "homepage_only")],
            }), width="stretch", hide_index=True)

        st.info("**Honest note on the numbers:** these scores were measured on a held-out, "
                "domain-disjoint slice of the real **URL-Phish** dataset. They describe how well the model "
                "separates *this dataset's* safe and phishing URLs. The two classes were collected "
                "differently (see the artefacts table: safe URLs are mostly `www.` homepages, phishing URLs "
                "are mostly https), so the model partly learns those habits, and legitimate https deep links "
                "can be flagged as phishing. Expect lower accuracy on URLs from other sources.")

# ---- About ----------------------------------------------------------------
with tab_about:
    st.markdown(
        """
### How PhishGuard AI works

1. **Parse the URL** into scheme, host, registered domain, sub-domains, path and query.
2. **Extract 28 lexical features**, such as URL length, number of dots and hyphens, raw IP
   addresses, `@` symbols, punycode, suspicious TLDs, sensitive keywords (`login`, `verify`, ...),
   brand names used in the wrong place, and hostname entropy.
3. **Score with scikit-learn.** The model was trained on the real URL-Phish dataset. Logistic
   Regression, Random Forest and Gradient Boosting are compared with 5-fold cross-validation on the
   training split (grouped by domain); the best by F1 is saved and then scored once on a held-out test set.
4. **Explain the result** with plain-language findings next to the probability.

### What it can and cannot do
- It reads only the *text* of the link. It never visits the site, so scanning is safe.
- It cannot see page content, certificates, domain age or blocklists, so a brand-new phishing site
  with a clean-looking URL can slip through, and an unusual but legitimate URL can be flagged.
- The training data's safe and phishing URLs were collected differently, so legitimate https
  links with long paths can be wrongly flagged. See *Model insights* for the measured numbers.
- Treat it as a quick first check, not a guarantee. When in doubt, type the website address
  yourself instead of clicking the link.

### Retrain on your own data
Provide a CSV with `url` and `label` columns (`0`/`safe`, `1`/`phishing`) and run:
`python train.py --data your_urls.csv`. The default is the bundled URL-Phish `data/Dataset.csv`.
        """
    )

st.markdown(f'<div class="pg-footer">PhishGuard AI v{__version__} · Built with Python, '
            "Streamlit and scikit-learn</div>", unsafe_allow_html=True)
