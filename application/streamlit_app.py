"""SMS Shield. The same Streamlit app runs in native Python and in Stlite."""
from __future__ import annotations

import csv
import html
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(APP))
sys.path.insert(0, str(ROOT / "source_code"))
from portable_runtime import PortableModel, tokenize
from ui_data import LocalModel, dashboard_from_run, discover_run, json_read, operating_point

st.set_page_config(page_title="SMS Shield", page_icon="✉", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"<style>{(APP / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
# New native Streamlit uses width; the pinned browser runtime retains the older API.
FLUID = {"width": "stretch"} if tuple(int(v) for v in st.__version__.split(".")[:2]) >= (1, 60) else {"use_container_width": True}


@st.cache_data(show_spinner=False)
def load_dashboard(kind, location):
    return dashboard_from_run(Path(location)) if kind == "local" else json_read(Path(location) / "dashboard.json")


@st.cache_resource(show_spinner=False)
def load_model(kind, location, model):
    return LocalModel(location, model) if kind == "local" else PortableModel(location, model)


def pct(value):
    return f"{value * 100:.2f}%"


def safe_csv(frame):
    # Preserve text while avoiding spreadsheet formulas in user-provided text columns.
    frame = frame.copy()
    for name in frame.select_dtypes(include=["object", "string"]).columns:
        frame[name] = frame[name].map(lambda x: "'" + x if isinstance(x, str) and x.startswith(("=", "+", "-", "@")) else x)
    return frame.to_csv(index=False).encode("utf-8-sig")


def fill_example(text):
    st.session_state.sms_input = text


def metric_row(values):
    for column, (label, value, detail) in zip(st.columns(len(values)), values):
        column.metric(label, value)
        if detail:
            column.caption(detail)


def plot_lines(data, x, y, group=None, title=None, percent=False, colors=None):
    spec = {"mark": {"type": "line", "strokeWidth": 2.5}, "height": 245,
            "encoding": {"x": {"field": x, "type": "quantitative", "title": "Epoch" if x == "epoch" else "Decision threshold"},
                         "y": {"field": y, "type": "quantitative", "title": title or y}},
            "config": {"view": {"stroke": None}, "axis": {"labelFontSize": 12, "titleFontSize": 13, "gridColor": "#edf1f5"}}}
    if percent:
        spec["encoding"]["y"]["axis"] = {"format": ".0%"}
        spec["encoding"]["y"]["scale"] = {"domain": [0, 1]}
    if group:
        spec["encoding"]["color"] = {"field": group, "type": "nominal", "title": None,
                                        "scale": {"range": colors or ["#0b8f87", "#d98b61"]}}
    spec["encoding"]["tooltip"] = [{"field": x, "type": "quantitative"}, {"field": y, "type": "quantitative", "format": ".4f"}]
    st.vega_lite_chart(pd.DataFrame(data), spec, **FLUID)


try:
    run = discover_run(ROOT)
    kind, location = ("local", str(run)) if run else ("demo", str(APP / "assets"))
    if not run and not (APP / "assets" / "baseline.json").is_file():
        st.title("SMS Shield")
        st.info("Extract SMS_Shield_Runtime_Artifacts_EN.zip into the project root so that outputs, application and source_code are siblings. Your trained models will be loaded without retraining.")
        st.code(r'.\.venv\Scripts\python.exe -m streamlit run .\application\streamlit_app.py', language="powershell")
        st.stop()
    with st.spinner("Loading saved experiments and models..."):
        dashboard = load_dashboard(kind, location)
        provenance = dashboard["source"]
        if provenance.get("kind") == "local":
            provenance["description"] = "Local completed training run"
            provenance["note"] = "Results from the actual saved local experiment."
        else:
            provenance["description"] = "Bundled demonstration model - UCI reproduction"
            provenance["note"] = "Development reproduction on UCI data; separate from the Windows experiment."
except Exception as exc:
    st.error(f"Unable to load the model or experiment: {exc}")
    st.info("Confirm that training completed and that the outputs, source_code and application folders are intact.")
    st.stop()

NAMES = {"baseline": "Logistic regression - TF-IDF", "cnn": "TextCNN - Deep learning"}
PAGES = ["SMS detection", "Batch detection", "Threshold laboratory", "Experiments and data", "Project and methods"]
with st.sidebar:
    st.markdown("<div class=\"brand\"><div class=\"brand-symbol\"><svg width=\"25\" height=\"25\" viewBox=\"0 0 24 24\" fill=\"none\"><path d=\"M12 2 21 6v6c0 5-6 9-9 10-3-1-9-5-9-10V6l9-4Z\" stroke=\"white\" stroke-width=\"1.6\"/><path d=\"m8 12 3 3 5-6\" stroke=\"white\" stroke-width=\"1.8\" stroke-linecap=\"round\"/></svg></div><div><div class=\"brand-title\">Shield</div><div class=\"brand-sub\">SMS SHIELD</div></div></div>", unsafe_allow_html=True)
    page = st.radio("Workspace", PAGES, label_visibility="collapsed", key="page")
    st.divider()
    model_names = list(dashboard["models"])
    model_name = st.selectbox("Model", model_names,
                             index=model_names.index(dashboard["recommended_model"]),
                             format_func=lambda name: NAMES.get(name, name), key="model_name")
    info = dashboard["models"][model_name]
    policy = st.selectbox("Decision policy", ["False-positive control", "Default threshold", "Custom threshold"], key="policy")
    controlled = float(info["controlled_threshold"])
    if policy == "Custom threshold":
        threshold = st.slider("Custom decision threshold", 0., 1., .5, .01, key="custom_threshold")
    else:
        threshold = controlled if policy == "False-positive control" else .5
        st.caption(f"Current threshold: {threshold:.6f}")
    st.caption("A score above the threshold is classified as spam. A higher threshold is usually more conservative.")
    st.divider()
    st.markdown(f'<div class="model-note">{html.escape(dashboard["source"]["description"])}<br>Training complete. No online retraining required.</div>', unsafe_allow_html=True)
    st.caption("An English SMS course application. Model scores are not fraud probabilities.")

st.markdown(f'<div class="eyebrow">SMS SHIELD / {html.escape(page)}</div>', unsafe_allow_html=True)
st.markdown(f'<span class="source-pill">{html.escape(dashboard["source"]["description"])}</span>', unsafe_allow_html=True)
runtime = load_model(kind, location, model_name)


def single_detection():
    st.markdown("<div class=\"hero-title\">Detect spam.<br><span>Understand the decision.</span></div><div class=\"hero-desc\">Paste an English SMS to inspect the model decision, score and evidence. Adjust the threshold to balance spam detection against retaining legitimate messages.</div>", unsafe_allow_html=True)
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.subheader("Enter an English SMS")
        st.caption("Try an example or paste your own message.")
        examples = [("Everyday conversation", "Can we meet at the library tomorrow morning?"),
                    ("Prize notification", "Congratulations! You have won a free prize. Call now to claim your reward!"),
                    ("Appointment reminder", "Your appointment is scheduled for Monday at 10 am. Please reply to confirm.")]
        for column, (label, text) in zip(st.columns(3), examples):
            column.button(label, on_click=fill_example, args=(text,), **FLUID, key=f"example_{label}")
        with st.form("detect_form"):
            message = st.text_area("Message text", height=175, max_chars=3000,
                                   placeholder="Paste an English SMS here…", key="sms_input", label_visibility="collapsed")
            submitted = st.form_submit_button("Analyze message", type="primary", **FLUID)
        st.caption("Messages are analyzed in this session only and are not added to training data or a database.")
        if submitted:
            if not message.strip():
                st.warning("Enter a message first.")
                st.session_state.pop("last_single_text", None)
            elif not re.search(r"[A-Za-z]", message):
                st.warning("Enter a message containing English letters. This model was trained on English SMS.")
                st.session_state.pop("last_single_text", None)
            else:
                st.session_state.last_single_text = message.strip()
    with right:
        text = st.session_state.get("last_single_text")
        if text:
            score = float(runtime.score_texts([text])[0])
            spam = score > threshold
            label = "Suspected spam" if spam else "Legitimate message"
            description = "The model score exceeds the decision threshold. Review this message carefully." if spam else "The model score does not exceed the threshold. The current policy retains this message."
            st.markdown(f'<div class="result-card {"spam" if spam else ""}"><div class="result-icon">{"!" if spam else "✓"}</div><div class="result-title">{label}</div><div class="result-desc">{description}</div><div class="score-label"><span>Spam score</span><span class="score-number">{score:.3f}</span></div><div class="score-track"><div class="score-fill" style="width:{score*100:.3f}%"></div><div class="score-tick" style="left:{threshold*100:.3f}%"></div></div><div class="score-note">Decision threshold {threshold:.3f} · {html.escape(NAMES[model_name])}</div></div>', unsafe_allow_html=True)
            if abs(score - threshold) < .05:
                st.info("The score is close to the threshold. Consider manual review. This distance-based hint is not a statistical confidence interval.")
            st.caption("Message being analyzed")
            st.markdown(f'<div class="quote">{html.escape(text)}</div>', unsafe_allow_html=True)
            download = {"text": text, "predicted_label": "spam" if spam else "ham", "spam_score": score,
                        "threshold": threshold, "model": model_name, "policy": policy,
                        "model_source": dashboard["source"]}
            st.download_button("Download this result", json.dumps(download, ensure_ascii=False, indent=2),
                               file_name="sms_detection.json", mime="application/json", **FLUID)
            if model_name == "cnn" and len(tokenize(text)) > 128:
                st.caption("This message exceeds the CNN limit. Only the first 128 tokens are analyzed.")
        else:
            st.markdown("<div class=\"result-card empty\"><div class=\"result-icon\"><svg width=\"46\" height=\"46\" viewBox=\"0 0 48 48\" fill=\"none\"><rect x=\"5\" y=\"10\" width=\"38\" height=\"28\" rx=\"6\" stroke=\"#91aaa9\" stroke-width=\"1.6\"/><path d=\"m7 13 17 13 17-13\" stroke=\"#91aaa9\" stroke-width=\"1.6\"/></svg></div><div class=\"result-title\" style=\"font-size:1.35rem\">Ready for your first message</div><div class=\"result-desc\">Enter a message and select Analyze message.<br>The model result will appear here.</div></div>", unsafe_allow_html=True)
    text = st.session_state.get("last_single_text")
    if text and model_name == "baseline":
        with st.expander("Explore feature contributions", expanded=False):
            explanation = runtime.explain(text)
            if explanation:
                frame = pd.DataFrame(explanation).sort_values("contribution")
                st.vega_lite_chart(frame, {"height": 260, "mark": {"type": "bar", "cornerRadiusEnd": 3},
                    "encoding": {"y": {"field": "term", "type": "nominal", "sort": "-x", "title": None},
                                 "x": {"field": "contribution", "type": "quantitative", "title": "Contribution to model log-odds"},
                                 "color": {"condition": {"test": "datum.contribution > 0", "value": "#d58b67"}, "value": "#0b8f87"},
                                 "tooltip": [{"field": "term"}, {"field": "contribution", "format": ".4f"}]},
                    "config": {"view": {"stroke": None}}}, **FLUID)
                st.caption("Positive values favor spam; negative values favor ham. These are actual TF-IDF times model-coefficient contributions, not handwritten keyword rules.")
            else:
                st.info("No terms matched the training vocabulary. The prediction mainly reflects the intercept.")
    elif text:
        st.caption("The CNN learns word-order and phrase features. Logistic-regression contributions are not presented as CNN explanations.")
    st.divider()
    metric_row([("Unique messages", f'{dashboard["quality"]["clean_rows"]:,}', "Deduplicate before splitting"),
                ("Models compared", str(len(dashboard["models"])), "Traditional and lightweight neural models"),
                ("Held-out test messages", str(dashboard["quality"]["partitions"]["test"]["rows"]), "Excluded from fitting and threshold selection")])


def batch_detection():
    st.title("Classify messages in batches.")
    st.caption("Upload a CSV with a text, message or v2 column. Review and download individual predictions.")
    template = pd.DataFrame({"text": ["Can we meet tomorrow morning?", "Claim your free prize now!"]})
    st.download_button("Download CSV template", safe_csv(template), "sms_template.csv", "text/csv")
    uploaded = st.file_uploader("Select an SMS CSV", type=["csv"], help="UTF-8 encoding; maximum 5 MB.")
    if not uploaded:
        st.info("Preview the uploaded CSV before classification. Empty rows and rows without English letters are flagged separately.")
        return
    if uploaded.size > 5_000_000:
        st.error("The file exceeds 5 MB. Split it into smaller files.")
        return
    try:
        frame = pd.read_csv(io.BytesIO(uploaded.getvalue()), keep_default_na=False, dtype=str, encoding="utf-8-sig")
    except Exception as exc:
        st.error(f"Unable to read CSV. Confirm UTF-8 encoding: {exc}")
        return
    if frame.empty:
        st.warning("The CSV has no data rows.")
        return
    if not len(frame.columns):
        st.warning("The CSV has no columns.")
        return
    preferred = next((c for c in ["text", "message", "v2"] if c in frame), frame.columns[0])
    column = st.selectbox("Message column", frame.columns.tolist(), index=frame.columns.tolist().index(preferred))
    signature = hashlib.sha256(uploaded.getvalue()).hexdigest() + ":" + column
    limit = 500 if model_name == "baseline" else 100
    if len(frame) > limit:
        st.warning(f"This model supports at most {limit} rows per batch. Split the CSV.")
        return
    st.dataframe(frame.head(8), **FLUID, hide_index=True)
    if st.button("Run batch detection", type="primary"):
        texts = frame[column].tolist()
        valid = [i for i, text in enumerate(texts) if text.strip() and re.search(r"[A-Za-z]", text)]
        result = frame.copy()
        result["predicted_label"] = "invalid_input"
        result["spam_score"] = np.nan
        result["threshold"] = threshold
        result["model"] = model_name
        progress = st.progress(0., text="Analyzing messages...")
        for start in range(0, len(valid), 16):
            indices = valid[start:start + 16]
            scores = runtime.score_texts([texts[i] for i in indices])
            result.loc[indices, "spam_score"] = scores
            result.loc[indices, "predicted_label"] = ["spam" if score > threshold else "ham" for score in scores]
            progress.progress(min((start + len(indices)) / max(len(valid), 1), 1.), text=f"Processed {min(start+16,len(valid))}/{len(valid)} valid messages")
        progress.empty()
        st.session_state.batch_result = {"data": result, "file": signature, "model": model_name,
                                         "threshold": threshold, "valid": len(valid)}
    stored = st.session_state.get("batch_result")
    if stored and stored["file"] == signature and stored["model"] == model_name and stored["threshold"] == threshold:
        result = stored["data"]
        metric_row([("Legitimate message", str((result.predicted_label == "ham").sum()), "ham"),
                    ("Suspected spam", str((result.predicted_label == "spam").sum()), "spam"),
                    ("Invalid input", str((result.predicted_label == "invalid_input").sum()), "Provide English message text")])
        st.dataframe(result, **FLUID, hide_index=True)
        st.download_button("Download all predictions", safe_csv(result), "sms_batch_predictions.csv", "text/csv", type="primary")
    elif stored:
        st.caption("The file, model or threshold changed. Run batch detection again to update the results.")


def threshold_lab():
    st.title("Understand the cost of false positives.")
    st.caption("Explore the independent threshold-selection set: how does each threshold trade spam detection against incorrectly flagging legitimate messages?")
    sample = dashboard["calibration"][model_name]
    default = operating_point(sample["labels"], sample["scores"], .5)
    current = st.slider("Experimental threshold", 0., 1., float(round(controlled, 2)), .01, key="lab_threshold")
    point = operating_point(sample["labels"], sample["scores"], current)
    metric_row([("Ham false-positive rate", pct(point["ham_false_positive_rate"]), f'Flagged {point["fp"]} legitimate messages'),
                ("Spam recall", pct(point["spam_recall"]), f'Detected {point["tp"]} spam messages'),
                ("Spam precision", pct(point["spam_precision"]), f'Missed {point["fn"]} spam messages')])
    curve = []
    for cutoff in np.linspace(0, 1, 101):
        values = operating_point(sample["labels"], sample["scores"], float(cutoff))
        for field, label in [("spam_recall", "Spam recall"), ("ham_false_positive_rate", "Ham false-positive rate")]:
            curve.append({"threshold": float(cutoff), "value": values[field], "metric": label})
    plot_lines(curve, "threshold", "value", "metric", percent=True)
    target = info["threshold_selection"]["target_empirical_ham_fpr"]
    st.info(f"Saved controlled threshold: {controlled:.6f}; selection rule: empirical ham FPR on the threshold-selection set <= {pct(target)}, maximizing spam recall within this constraint.")
    comparisons = []
    for label, cutoff in [("Default threshold", .5), ("Saved controlled threshold", controlled), ("Current experimental threshold", current)]:
        values = operating_point(sample["labels"], sample["scores"], cutoff)
        comparisons.append({"Policy": label, "Threshold": f"{cutoff:.6f}", "Ham false positives": values["fp"],
                            "Missed spam": values["fn"], "Recall": pct(values["spam_recall"]),
                            "False-positive rate": pct(values["ham_false_positive_rate"])})
    st.dataframe(pd.DataFrame(comparisons), **FLUID, hide_index=True)
    st.caption("This page uses threshold-selection data and does not overwrite saved models or final test results. The empirical 1% constraint does not guarantee the same rate on new data.")


def experiments():
    st.title("Traceable experiments, transparent results.")
    st.caption(dashboard["source"]["note"])
    tab1, tab2, tab3 = st.tabs(["Model comparison and errors", "Learning curves", "Data overview"])
    with tab1:
        summary = pd.DataFrame(dashboard["summary"])
        table = []
        for row in dashboard["summary"]:
            table.append({"Model": NAMES[row["model"]], "Policy": "Default 0.5" if row["policy"] == "default" else "False-positive control",
                          "Accuracy": pct(row["accuracy"]), "Spam F1": f'{row["spam_f1"]:.4f}',
                          "Recall": pct(row["spam_recall"]), "False-positive rate": pct(row["ham_false_positive_rate"]),
                          "False positives (FP)": row["fp"], "False negatives (FN)": row["fn"]})
        st.dataframe(pd.DataFrame(table), **FLUID, hide_index=True)
        st.download_button("Download original test metrics CSV", safe_csv(summary), "test_summary.csv", "text/csv")
        recommended = dashboard["recommended_model"]
        ap = dashboard["models"][recommended]["validation_metrics"]["average_precision"]
        st.caption(f"Recommended model: {NAMES[recommended]}; selected by validation AP={ap:.4f}. Test evaluation follows model and threshold locking.")
        saved_policy = st.radio("Inspect a locked policy", ["controlled", "default"], horizontal=True,
                                format_func=lambda value: "False-positive control" if value == "controlled" else "Default threshold", key="error_policy")
        test = pd.DataFrame(dashboard["test"][model_name])
        cutoff = controlled if saved_policy == "controlled" else .5
        predictions = test.spam_score.to_numpy() > cutoff
        test["Predicted label"] = np.where(predictions, "spam", "ham")
        test["Outcome"] = np.select([(test.label_id == 0) & predictions, (test.label_id == 1) & ~predictions],
                                ["Ham false positive (FP)", "Missed spam (FN)"], default="Correct")
        point = operating_point(test.label_id, test.spam_score, cutoff)
        left, right = st.columns([.8, 1.2], gap="large")
        with left:
            st.subheader("Confusion matrix")
            matrix = pd.DataFrame([[point["tn"], point["fp"]], [point["fn"], point["tp"]]],
                                  index=["True ham", "True spam"], columns=["Predicted ham", "Predicted spam"])
            st.dataframe(matrix, **FLUID)
            st.caption("FP means legitimate messages incorrectly flagged; FN means missed spam.")
        with right:
            st.subheader("Error-type distribution")
            bars = pd.DataFrame({"Type": ["False positive (FP)", "False negative (FN)"], "Message count": [point["fp"], point["fn"]]})
            st.vega_lite_chart(bars, {"height": 170, "mark": {"type": "bar", "cornerRadiusEnd": 4, "color": "#0b8f87"},
                 "encoding": {"x": {"field": "Message count", "type": "quantitative", "axis": {"tickMinStep": 1}},
                              "y": {"field": "Type", "type": "nominal", "title": None}},
                 "config": {"view": {"stroke": None}}}, **FLUID)
        selected_error = st.selectbox("Inspect error cases", ["All errors", "Ham false positive (FP)", "Missed spam (FN)"])
        errors = test[test["Outcome"] != "Correct"] if selected_error == "All errors" else test[test["Outcome"] == selected_error]
        st.dataframe(errors[["text", "label", "Predicted label", "spam_score", "Outcome"]], **FLUID, hide_index=True)
        st.download_button("Download selected errors", safe_csv(errors), "test_errors.csv", "text/csv")
    with tab2:
        history = pd.DataFrame(dashboard["history"])
        if history.empty:
            st.info("This run has no CNN training history.")
        else:
            best = dashboard["models"].get("cnn", {}).get("best_epoch")
            st.caption(f"Best CNN epoch: {best}. Selected by validation AP; training accuracy is measured with dropout active.")
            left, right = st.columns(2, gap="large")
            with left:
                st.subheader("Training and validation loss")
                records = history.melt(id_vars="epoch", value_vars=["train_loss", "validation_loss"], var_name="Series", value_name="loss")
                plot_lines(records.to_dict("records"), "epoch", "loss", "Series", title="Weighted BCE loss")
            with right:
                st.subheader("Validation performance")
                records = history.melt(id_vars="epoch", value_vars=["validation_ap", "validation_spam_f1"], var_name="Series", value_name="value")
                plot_lines(records.to_dict("records"), "epoch", "value", "Series", title="AP / F1", percent=True)
            with st.expander("Inspect metrics by epoch"):
                st.dataframe(history, **FLUID, hide_index=True)
                st.download_button("Download training history", safe_csv(history), "cnn_history.csv", "text/csv")
            st.caption("Falling training loss and rising validation loss can indicate overfitting. Analyze both loss and validation metrics while retaining the actual experimental results.")
    with tab3:
        quality = dashboard["quality"]
        metric_row([("Raw messages", f'{quality["parsed_rows"]:,}', "UCI SMS Spam Collection"),
                    ("Duplicates removed", str(quality["duplicate_rows_removed"]), "Duplicate messages after normalization"),
                    ("Retained messages", f'{quality["clean_rows"]:,}', "Includes both ham and spam")])
        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("Class distribution by partition")
            rows = [{"partition": name, "label": label, "count": values[label]}
                    for name, values in quality["partitions"].items() for label in ("ham", "spam")]
            st.vega_lite_chart(pd.DataFrame(rows), {"height": 260, "mark": "bar", "encoding": {
                "x": {"field": "partition", "type": "nominal", "title": None, "sort": ["train", "validation", "calibration", "test"], "axis": {"labelAngle": 0}},
                "y": {"field": "count", "type": "quantitative", "title": "Message count"},
                "color": {"field": "label", "type": "nominal", "scale": {"range": ["#0b8f87", "#d98b61"]}, "title": None}},
                "config": {"view": {"stroke": None}}}, **FLUID)
        with right:
            st.subheader("Training-message length")
            st.vega_lite_chart(pd.DataFrame(dashboard["length_histogram"]), {"height": 260, "mark": {"type": "line", "strokeWidth": 2.5},
                "encoding": {"x": {"field": "length", "type": "quantitative", "title": "Characters (50-character bins)"},
                             "y": {"field": "count", "type": "quantitative", "title": "Message count"},
                             "color": {"field": "label", "type": "nominal", "scale": {"range": ["#0b8f87", "#d98b61"]}, "title": None}},
                "config": {"view": {"stroke": None}}}, **FLUID)
        st.caption("Train: fitting; validation: model and checkpoint selection; calibration: threshold selection; test: final evaluation only.")


def project_methods():
    st.title("From data to practical decisions.")
    st.markdown("**Problem:** Classify English SMS while exposing the trade-off between incorrectly flagging legitimate messages and missing spam. Target users include message reviewers and batch analysts.")
    st.subheader("Data science pipeline")
    steps = [("Data collection", "Read UCI SMS Spam Collection locally and retain provenance and the file hash."),
             ("Cleaning and deduplication", "Normalize Unicode, case and whitespace; remove duplicates and groups with conflicting labels."),
             ("Disjoint partitions", "Approximately 65% training, 10% validation, 10% threshold selection and 15% test, stratified without overlap."),
             ("Features and models", "Fit TF-IDF and the vocabulary on training data only; compare logistic regression with TextCNN."),
             ("Threshold selection", "Maximize spam recall subject to an empirical ham FPR constraint on the threshold-selection set."),
             ("Evaluation and interaction", "Lock models and policies before testing, then provide detection, visualizations and per-message downloads.")]
    st.markdown('<div class="pipeline">' + ''.join(f'<div class="pipeline-card"><strong>{a}</strong><p>{b}</p></div>' for a,b in steps) + '</div>', unsafe_allow_html=True)
    st.subheader("System architecture and UI/UX")
    st.markdown("<div class=\"architecture\"><div class=\"arch-row\"><strong>Interface</strong><span>Streamlit: SMS input, CSV upload, threshold controls, charts and downloads</span></div><div class=\"arch-row\"><strong>Inference</strong><span>Shared tokenizer to TF-IDF/logistic regression or TextCNN, then score and threshold decision</span></div><div class=\"arch-row\"><strong>Experiments</strong><span>Offline training to saved models and reports, loaded by native Python or browser execution</span></div></div>", unsafe_allow_html=True)
    st.markdown("Detection is the home page. Batch processing and threshold controls remain accessible. Analysis pages show actual metrics and errors. Results identify the model, policy and provenance for review.")
    st.subheader("Four implemented challenge responses")
    for title, description in [("Duplicate leakage can inflate evaluation", "Normalize and deduplicate before splitting; fit the vocabulary and TF-IDF on training data only."),
                               ("Class imbalance and misleading accuracy", "Use class-weighted fitting and report spam precision, recall, F1 and AP alongside ham FPR."),
                               ("Reducing false positives can increase missed spam", "Use an empirical FPR constraint, select thresholds independently and expose FP, FN and threshold curves."),
                               ("Consistency between models and deployment", "Native mode loads the original backend; browser mode uses exported parameters and NumPy inference, with score comparisons.")]:
        with st.expander(title):
            st.write(description)
    st.subheader("Data, third-party libraries and limitations")
    st.markdown("Dataset: [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), Almeida & Hidalgo (2011), [DOI:10.24432/C5CC84](https://doi.org/10.24432/C5CC84), CC BY 4.0.")
    st.markdown("Libraries: Streamlit, NumPy, pandas, scikit-learn, PyTorch, joblib, Matplotlib and tqdm. Browser execution uses [Stlite](https://github.com/whitphx/stlite) and Pyodide. TextCNN is a lightweight adaptation inspired by [Kim (2014)](https://aclanthology.org/D14-1181/).")
    st.info("The model reflects an older English SMS distribution. Scores are uncalibrated; coverage of modern scams and other languages is limited. Similar templates may remain, and empirical FPR constraints do not guarantee future FPR.")
    with st.expander("Inspect experiment provenance and reproducibility"):
        st.write(dashboard["source"]["note"])
        st.json(dashboard["source"])
    with st.expander("Course demonstration and submission"):
        st.markdown("Suggested nine-minute recording: one minute on the problem and pipeline, six minutes demonstrating detection, batch processing, thresholds and errors, and two minutes on results, challenges and architecture. Actual demonstration should exceed half of the video.")
        st.markdown("This app supports deployment and visualization. The course also requires a PDF report, a source-code archive, a video of at most ten minutes and a signed VeriGuide receipt. Supply model download links separately; exclude learned weights from the source archive.")


{"SMS detection": single_detection, "Batch detection": batch_detection, "Threshold laboratory": threshold_lab,
 "Experiments and data": experiments, "Project and methods": project_methods}[page]()
st.markdown("<div class=\"app-footer\"><span>SMS Shield</span><span>English SMS Detection and False-Positive Control - Data Science in Practice</span></div>", unsafe_allow_html=True)
