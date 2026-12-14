"""Topic Classifier - web interface.   Run:  streamlit run app.py"""
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from predict import TopicClassifier, CONFIDENCE_THRESHOLD

st.set_page_config(page_title="News Topic Classifier", page_icon="📰", layout="centered")
ICONS = {"world": "🌍", "sports": "⚽", "business": "💼", "sci/tech": "🔬"}
EXAMPLES = {
    "Politics": "The president met foreign leaders to discuss the peace agreement and the ceasefire",
    "Sports": "Egypt won the match 2-1 after a penalty in extra time",
    "Business": "The central bank increased interest rates and the stock market dropped",
    "Tech": "Apple released a new iPhone with an AI chip and a better camera",
    "Out of scope": "I like to eat pizza with my friends at home",
}


@st.cache_resource
def load():
    return TopicClassifier()


if not os.path.exists(os.path.join(os.path.dirname(__file__), "models", "model.joblib")):
    st.error("Model not found. Run `python src/train.py` first."); st.stop()
clf = load()

st.title("📰 News Topic Classifier")
st.caption("Trained on 120,000 real news articles (AG News) · TF-IDF + calibrated Linear SVM · "
           f"test accuracy {clf.metrics['accuracy']:.1%}")

tab_one, tab_batch, tab_perf = st.tabs(["Classify text", "Classify a file", "Model performance"])

with tab_one:
    ex = st.selectbox("Try an example", ["(write your own)"] + list(EXAMPLES))
    text = st.text_area("News text (English)", EXAMPLES.get(ex, ""), height=120, key=f"t_{ex}")
    if st.button("Classify", type="primary") and text.strip():
        r = clf.predict(text)
        if r["label"].startswith("Uncertain"):
            st.warning(f"❓ Uncertain / out of scope  (best guess: {r.get('best_guess', '-')}, {r['confidence']:.0%})")
        else:
            st.success(f"{ICONS[r['label']]}  **{r['label'].upper()}**  —  confidence {r['confidence']:.0%}")
        if r["probs"]:
            st.bar_chart(pd.Series(r["probs"], name="probability"), height=220)
        if r["keywords"] and not r["label"].startswith("Uncertain"):
            st.write("**Because of:** " + ", ".join(f"`{w}`" for w, _ in r["keywords"]))
        st.caption(f"The app answers “Uncertain” when confidence is below {CONFIDENCE_THRESHOLD:.0%} or the text has too little topic vocabulary.")

with tab_batch:
    st.write("Upload a CSV with a column named **text** (or paste one text per line) and download the predictions.")
    up = st.file_uploader("CSV file", type="csv")
    lines = st.text_area("…or one text per line", height=100, key="lines")
    texts = None
    if up is not None:
        df = pd.read_csv(up)
        if "text" in df.columns: texts = df["text"].fillna("").astype(str).tolist()
        else: st.error("The CSV needs a column called 'text'.")
    elif lines.strip():
        texts = [l for l in lines.splitlines() if l.strip()]
    if texts:
        rows = [clf.predict(t) for t in texts]
        out = pd.DataFrame({"text": texts, "topic": [r["label"] for r in rows],
                            "confidence": [round(r["confidence"], 3) for r in rows]})
        st.dataframe(out, width="stretch")
        st.download_button("Download CSV", out.to_csv(index=False).encode(), "predictions.csv", "text/csv")

with tab_perf:
    res = os.path.join(os.path.dirname(__file__), "results")
    for f, cap in (("baseline_vs_improved.png", "Baseline vs improved"), ("confusion_improved.png", "Confusion matrix (improved)"),
                   ("learning_curve.png", "Effect of dataset size")):
        if os.path.exists(os.path.join(res, f)): st.image(os.path.join(res, f), caption=cap)
    for f in ("step_by_step.csv", "per_class_metrics.csv"):
        if os.path.exists(os.path.join(res, f)): st.dataframe(pd.read_csv(os.path.join(res, f)), width="stretch")
