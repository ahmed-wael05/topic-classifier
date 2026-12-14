"""Train + evaluate: Baseline (original project) vs Improved pipeline.
Run:  python src/train.py            (about 3-6 minutes on a normal laptop)
Outputs: models/model.joblib, results/*.png|csv|json
"""
import json
import os
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (MODEL_DIR, RANDOM_STATE, RESULTS_DIR, load_split, preprocess_baseline,
                    preprocess_light)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def tfidf(min_df=1):
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=min_df)


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision_macro": p, "recall_macro": r, "f1_macro": f}


def fit_eval(name, make_clf, Xtr, ytr, Xte, yte, min_df=1):
    t = time.time()
    model = Pipeline([("tfidf", tfidf(min_df)), ("clf", make_clf())]).fit(Xtr, ytr)
    pred = model.predict(Xte)
    m = metrics(yte, pred)
    m["train_seconds"] = round(time.time() - t, 1)
    print(f"  {name:<46} acc={m['accuracy']:.4f}  P={m['precision_macro']:.4f}  R={m['recall_macro']:.4f}  F1={m['f1_macro']:.4f}  ({m['train_seconds']}s)")
    return model, pred, m


def plot_cm(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=30)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    print("Loading AG News ...")
    tr_all, y_all = load_split("train")                 # 120,000 real news articles
    te_all, y_test = load_split("test")                 # 7,600 official test articles (never used for tuning)
    tr_20k, y_20k = load_split("train", 5000)           # the original project's sample
    print(f"  full train = {len(tr_all):,} | test = {len(te_all):,} | baseline sample = {len(tr_20k):,}")

    base_tr = [preprocess_baseline(t) for t in tr_20k]
    base_te = [preprocess_baseline(t) for t in te_all]
    base_all = [preprocess_baseline(t) for t in tr_all]
    light_all = [preprocess_light(t) for t in tr_all]
    light_te = [preprocess_light(t) for t in te_all]
    labels = sorted(set(y_test))

    # ------------------------------------------------------------------ ablation
    print("\n== Step-by-step comparison (test set = 7,600 official articles) ==")
    steps, models = [], {}
    def add(step, model, pred, m):
        steps.append({"step": step, **m}); models[step] = (model, pred)

    s0 = "0. Baseline (20k, stem+stopwords, LinearSVC)"
    add(s0, *fit_eval(s0, lambda: LinearSVC(C=1.0), base_tr, y_20k, base_te, y_test))
    s1 = "1. + full dataset (120k)"
    add(s1, *fit_eval(s1, lambda: LinearSVC(C=1.0), base_all, y_all, base_te, y_test))
    s2 = "2. + light cleaning (keep stopwords/digits, no stem)"
    add(s2, *fit_eval(s2, lambda: LinearSVC(C=1.0), light_all, y_all, light_te, y_test, min_df=2))

    # ---- hyper-parameter tuning on a VALIDATION split of the training data (test set untouched)
    Xa, Xv, ya, yv = train_test_split(light_all, y_all, test_size=0.1, stratify=y_all, random_state=RANDOM_STATE)
    print("\n== Tuning C on a 10% validation split ==")
    best_c, best_acc, tuning = 1.0, 0, []
    for c in (0.1, 0.3, 0.5, 1.0, 2.0):
        mdl = Pipeline([("tfidf", tfidf(2)), ("clf", LinearSVC(C=c))]).fit(Xa, ya)
        acc = accuracy_score(yv, mdl.predict(Xv))
        tuning.append({"C": c, "val_accuracy": acc}); print(f"  C={c:<4} val acc = {acc:.4f}")
        if acc > best_acc: best_c, best_acc = c, acc
    print(f"  >>> best C = {best_c}")
    s3 = f"3. + tuned C={best_c}"
    add(s3, *fit_eval(s3, lambda: LinearSVC(C=best_c), light_all, y_all, light_te, y_test, min_df=2))

    # ---- model comparison on the improved features
    print("\n== Model comparison on the improved features ==")
    comp = []
    for nm, mk in (("Naive Bayes", lambda: MultinomialNB(alpha=0.1)),
                   ("Logistic Regression", lambda: LogisticRegression(max_iter=1000, C=20)),
                   ("Linear SVM", lambda: LinearSVC(C=best_c))):
        _, _, m = fit_eval(nm, mk, light_all, y_all, light_te, y_test, min_df=2)
        comp.append({"model": nm, **m})

    # ---- final model: calibrated SVM => honest probabilities for the confidence score
    s4 = "4. + calibrated probabilities (FINAL model)"
    final, pred_final, m_final = fit_eval(s4, lambda: CalibratedClassifierCV(LinearSVC(C=best_c), cv=3),
                                          light_all, y_all, light_te, y_test, min_df=2)
    add(s4, final, pred_final, m_final)
    joblib.dump({"model": final, "labels": final.named_steps["clf"].classes_.tolist(), "metrics": m_final},
                os.path.join(MODEL_DIR, "model.joblib"), compress=3)

    # ------------------------------------------------------------------ reports
    base_pred, fin_pred = models[s0][1], pred_final
    print("\n== Classification report: BASELINE ==\n" + classification_report(y_test, base_pred, digits=4))
    print("== Classification report: IMPROVED (final) ==\n" + classification_report(y_test, fin_pred, digits=4))

    def per_class(pred):
        p, r, f, s = precision_recall_fscore_support(y_test, pred, labels=labels, zero_division=0)
        return pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s}, index=labels)
    pb, pf = per_class(base_pred), per_class(fin_pred)
    per = pd.concat({"baseline": pb, "improved": pf}, axis=1)
    per.round(4).to_csv(os.path.join(RESULTS_DIR, "per_class_metrics.csv"))
    pd.DataFrame(steps).round(4).to_csv(os.path.join(RESULTS_DIR, "step_by_step.csv"), index=False)
    pd.DataFrame(comp).round(4).to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False)
    pd.DataFrame(tuning).to_csv(os.path.join(RESULTS_DIR, "tuning_C.csv"), index=False)

    plot_cm(confusion_matrix(y_test, base_pred, labels=labels), labels, "Baseline", os.path.join(RESULTS_DIR, "confusion_baseline.png"))
    plot_cm(confusion_matrix(y_test, fin_pred, labels=labels), labels, "Improved", os.path.join(RESULTS_DIR, "confusion_improved.png"))

    # bar chart baseline vs improved
    fig, ax = plt.subplots(figsize=(7, 4))
    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    x = np.arange(len(keys)); w = 0.38
    vb = [steps[0][k] for k in keys]; vi = [steps[-1][k] for k in keys]
    ax.bar(x - w/2, vb, w, label="Baseline", color="#9aa5b1"); ax.bar(x + w/2, vi, w, label="Improved", color="#2b6cb0")
    for i, (a, b) in enumerate(zip(vb, vi)):
        ax.text(i - w/2, a + .002, f"{a:.3f}", ha="center", fontsize=8); ax.text(i + w/2, b + .002, f"{b:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, ["Accuracy", "Precision\n(macro)", "Recall\n(macro)", "F1\n(macro)"])
    ax.set_ylim(min(vb) - .03, 1); ax.legend(); ax.set_title("Baseline vs Improved (test set)")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS_DIR, "baseline_vs_improved.png"), dpi=150); plt.close(fig)

    # learning curve: how much does dataset size matter?
    print("\n== Learning curve (training size vs test accuracy) ==")
    lc = []
    for n in (1000, 5000, 20000, 60000, len(light_all)):
        idx = np.random.RandomState(RANDOM_STATE).permutation(len(light_all))[:n]
        mdl = Pipeline([("tfidf", tfidf(2 if n > 5000 else 1)), ("clf", LinearSVC(C=best_c))]).fit([light_all[i] for i in idx], [y_all[i] for i in idx])
        acc = accuracy_score(y_test, mdl.predict(light_te)); lc.append((n, acc)); print(f"  n={n:>7,}  acc={acc:.4f}")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([a for a, _ in lc], [b for _, b in lc], "o-", color="#2b6cb0"); ax.set_xscale("log")
    ax.set_xlabel("Training articles"); ax.set_ylabel("Test accuracy"); ax.set_title("Effect of dataset size"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS_DIR, "learning_curve.png"), dpi=150); plt.close(fig)

    # error analysis
    err = pd.DataFrame({"text": te_all, "true": y_test, "predicted": fin_pred})
    conf = final.predict_proba(light_te).max(axis=1); err["confidence"] = conf.round(3)
    err[err.true != err.predicted].sort_values("confidence", ascending=False).head(30).to_csv(os.path.join(RESULTS_DIR, "top_errors.csv"), index=False)
    pairs = err[err.true != err.predicted].groupby(["true", "predicted"]).size().sort_values(ascending=False)
    print("\n== Most common confusions ==\n" + pairs.head(6).to_string())

    # confidence vs accuracy (does the confidence score mean something?)
    err["correct"] = err.true == err.predicted
    bins = pd.cut(err.confidence, [0, .5, .7, .9, 1.0001])
    cal = err.groupby(bins, observed=True)["correct"].agg(["mean", "count"]).round(4)
    cal.to_csv(os.path.join(RESULTS_DIR, "confidence_vs_accuracy.csv")); print("\n== Accuracy by confidence ==\n" + cal.to_string())

    json.dump({"steps": steps, "model_comparison": comp, "best_C": best_c, "learning_curve": lc,
               "confusions": {f"{a}->{b}": int(v) for (a, b), v in pairs.items()}},
              open(os.path.join(RESULTS_DIR, "summary.json"), "w"), indent=2, default=float)
    print("\nDone. Model saved to models/model.joblib, reports to results/")


if __name__ == "__main__":
    main()
