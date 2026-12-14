"""
Project 8 - Topic Classifier (Text Classification & Machine Learning)
Run:  python topic_classifier.py            (full pipeline + test inputs)
      python topic_classifier.py --interactive   (type your own sentences)
"""
import html
import os
import re
import sys
import urllib.request
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
CONFIDENCE_THRESHOLD = 0.45  # below this the model says "Uncertain"

# ============================================================================
# STUDENT 1 - START : Data & Text Preprocessing
# Improvement: custom stemmer + dataset inspection (class balance, before/after)
# ============================================================================
# AG News: ~127,000 real news articles in 4 topics (downloaded automatically the first time)
DATA_DIR = "data"
AG_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/{}.csv"
LABEL_NAMES = {1: "world", 2: "sports", 3: "business", 4: "sci/tech"}
SAMPLES_PER_CLASS = 5000   # 5000 x 4 = 20,000 training texts. Max is 30,000 per class (slower, a bit more accurate)


def download_ag_news():
    os.makedirs(DATA_DIR, exist_ok=True)
    for name in ("train", "test"):
        path = os.path.join(DATA_DIR, f"ag_news_{name}.csv")
        if not os.path.exists(path):
            print(f"Downloading AG News {name} set ...")
            urllib.request.urlretrieve(AG_URL.format(name), path)


def load_split(name, per_class=None):
    """Returns (texts, labels). Text = title + description. per_class = random sample size per topic."""
    download_ag_news()
    df = pd.read_csv(os.path.join(DATA_DIR, f"ag_news_{name}.csv"),
                     header=None, names=["label", "title", "desc"])
    if per_class:
        df = df.groupby("label").sample(per_class, random_state=RANDOM_STATE)
    texts = (df["title"].fillna("") + ". " + df["desc"].fillna("")).map(html.unescape)
    return texts.tolist(), df["label"].map(LABEL_NAMES).tolist()


# Small stop-word list (no downloads needed -> works offline)
STOP_WORDS = set("""
a an the and or but if of to in on at by for with from as is are was were be been being it its this that these those
he she they we you i his her their our your my me him them us do does did has have had will would can could should
may might must not no so than too very just about after before over under into out up down off again then there here
when where why how all any both each few more most other some such only own same s t during while because until
""".split())


def simple_stem(word):
    """Very light stemmer: removes common English suffixes (our own improvement)."""
    for suffix in ("ing", "edly", "ed", "ly", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def preprocess(text, stem=True):
    """lowercase -> keep letters only -> remove stop-words -> stemming."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [w for w in text.split() if w not in STOP_WORDS and len(w) > 1]
    if stem:
        words = [simple_stem(w) for w in words]
    return " ".join(words)


def load_dataset():
    """Returns (texts, labels) of the training sample."""
    return load_split("train", SAMPLES_PER_CLASS)


def inspect_dataset():
    """Prints class balance + a preprocessing example."""
    texts, labels = load_dataset()
    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Total texts: {len(texts)}")
    for label, n in Counter(labels).items():
        print(f"  - {label:<12}: {n} texts")
    print("\nPreprocessing example:")
    print(f"  before: {texts[0]}")
    print(f"  after : {preprocess(texts[0])}")
# ============================================================================
# STUDENT 1 - END
# ============================================================================


# ============================================================================
# STUDENT 2 - START : Feature Extraction (TF-IDF) & Model Training
# Improvement: compare 3 models with 5-fold cross-validation, pick the best
# ============================================================================
def build_models():
    """Each model = TF-IDF (unigrams + bigrams) followed by a classifier."""
    def tfidf():
        return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)

    return {
        "Naive Bayes": Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB(alpha=0.5))]),
        "Logistic Regression": Pipeline([("tfidf", tfidf()),
                                         ("clf", LogisticRegression(max_iter=1000, C=10))]),
        "Linear SVM": Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(C=1.0))]),
    }


def prepare_data():
    """Train = sample of the official train file, Test = the official test file (7,600 articles)."""
    tr_texts, y_train = load_split("train", SAMPLES_PER_CLASS)
    te_texts, y_test = load_split("test")
    X_train = [preprocess(t) for t in tr_texts]
    X_test = [preprocess(t) for t in te_texts]
    return X_train, X_test, y_train, y_test


def compare_models(X_train, y_train):
    """5-fold cross-validation on the training set. Returns (best_name, results)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    print("=" * 60)
    print("MODEL COMPARISON (5-fold cross-validation on training data)")
    print("=" * 60)
    for name, model in build_models().items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        results[name] = scores.mean()
        print(f"  {name:<20} mean acc = {scores.mean():.3f}  (+/- {scores.std():.3f})")
    best = max(results, key=results.get)
    print(f"\n  >>> Best model: {best}")
    return best, results


def train_best_model(X_train, y_train, best_name):
    """Fits the winning model on the full training set."""
    model = build_models()[best_name]
    model.fit(X_train, y_train)
    return model
# ============================================================================
# STUDENT 2 - END
# ============================================================================


# ============================================================================
# STUDENT 3 - START : Evaluation, Prediction & Visualization
# Improvements: confidence score, "because of words" explanation,
#               out-of-scope detection, confusion matrix saved as PNG,
#               interactive mode
# ============================================================================
def evaluate(model, X_test, y_test, model_name, save_path="confusion_matrix.png"):
    """Prints accuracy + classification report + confusion matrix and saves the plot."""
    y_pred = model.predict(X_test)
    labels = sorted(set(y_test))

    print("\n" + "=" * 60)
    print(f"EVALUATION ON TEST SET  ({model_name})")
    print("=" * 60)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}\n")
    print("Classification report:")
    print(classification_report(y_test, y_pred, labels=labels, zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("Confusion matrix (rows = true, columns = predicted):")
    print(" " * 13 + "".join(f"{l[:10]:>11}" for l in labels))
    for label, row in zip(labels, cm):
        print(f"{label:<13}" + "".join(f"{v:>11}" for v in row))

    _plot_confusion_matrix(cm, labels, save_path)
    print(f"\nConfusion matrix image saved to: {save_path}")


def _plot_confusion_matrix(cm, labels, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=30)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted topic")
    ax.set_ylabel("True topic")
    ax.set_title("Confusion Matrix")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _probabilities(model, text):
    """Class probabilities (LinearSVC has none, so we use softmax over its scores)."""
    clf = model.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return model.predict_proba([text])[0]
    scores = model.decision_function([text])[0]
    e = np.exp(scores - scores.max())
    return e / e.sum()


def _top_keywords(model, text, predicted_label, k=4):
    """Words in the text that contribute most to the predicted class."""
    tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    vocab = np.array(tfidf.get_feature_names_out())
    row = tfidf.transform([text])
    idx = row.nonzero()[1]
    if len(idx) == 0:
        return []
    class_idx = list(clf.classes_).index(predicted_label)
    weights = clf.feature_log_prob_[class_idx] if hasattr(clf, "feature_log_prob_") else \
        (clf.coef_[class_idx] if clf.coef_.shape[0] > 1 else clf.coef_[0])
    contrib = row.toarray()[0][idx] * weights[idx]
    top = idx[np.argsort(contrib)[::-1][:k]]
    return [vocab[i] for i in top]


def predict_text(model, text, show=True):
    """Predicts the topic of a new text. Returns (label, confidence)."""
    clean = preprocess(text)
    probs = _probabilities(model, clean)
    classes = model.named_steps["clf"].classes_
    order = np.argsort(probs)[::-1]
    best, conf = classes[order[0]], probs[order[0]]
    uncertain = conf < CONFIDENCE_THRESHOLD or not clean.strip()
    label = "Uncertain / out of scope" if uncertain else best

    if show:
        print(f'\nText      : "{text}"')
        print(f"Prediction: {label.upper()}   (confidence {conf:.0%})")
        print("Top-3     : " + ", ".join(f"{classes[i]} {probs[i]:.0%}" for i in order[:3]))
        if not uncertain:
            kws = _top_keywords(model, clean, best)
            if kws:
                print("Because of words: " + ", ".join(kws))
    return label, conf


TEST_INPUTS = [
    "The president met foreign leaders to discuss the peace agreement and the ceasefire",
    "Thousands of protesters marched in the capital demanding that the government resign",
    "The striker scored a late goal and the fans went wild in the stadium",
    "Egypt won the match 2-1 after a penalty in extra time",
    "The central bank increased interest rates and the stock market dropped",
    "The company's profit grew 20 percent after the merger with a rival",
    "Apple released a new iPhone with an AI chip and a better camera",
    "Scientists built a robot that learns with a neural network",
    "Python code on the server was hacked, the data leaked",
    "I like to eat pizza with my friends at home",          # out of scope on purpose
]


def main():
    inspect_dataset()                                           # Student 1
    X_train, X_test, y_train, y_test = prepare_data()           # Student 2
    best_name, _ = compare_models(X_train, y_train)             # Student 2
    model = train_best_model(X_train, y_train, best_name)       # Student 2
    evaluate(model, X_test, y_test, best_name)                  # Student 3

    print("\n" + "=" * 60)
    print("PREDICTING NEW TEXTS")
    print("=" * 60)
    for text in TEST_INPUTS:                                    # Student 3
        predict_text(model, text)

    if "--interactive" in sys.argv:
        print("\nType a sentence (or 'q' to quit):")
        while True:
            text = input("> ").strip()
            if text.lower() in {"q", "quit", "exit"}:
                break
            if text:
                predict_text(model, text)
# ============================================================================
# STUDENT 3 - END
# ============================================================================


if __name__ == "__main__":
    main()
