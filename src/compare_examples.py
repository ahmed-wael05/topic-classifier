"""Baseline vs improved on hand-written sentences (including out-of-scope ones)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from common import load_split, preprocess_baseline, RESULTS_DIR
from predict import TopicClassifier

S = [("The president met foreign leaders to discuss the peace agreement and the ceasefire", "world"),
     ("Thousands of protesters marched in the capital demanding that the government resign", "world"),
     ("The striker scored a late goal and the fans went wild in the stadium", "sports"),
     ("Egypt won the match 2-1 after a penalty in extra time", "sports"),
     ("The central bank increased interest rates and the stock market dropped", "business"),
     ("The company's profit grew 20 percent after the merger with a rival", "business"),
     ("Apple released a new iPhone with an AI chip and a better camera", "sci/tech"),
     ("Scientists built a robot that learns with a neural network", "sci/tech"),
     ("Python code on the server was hacked, the data leaked", "sci/tech"),
     ("I like to eat pizza with my friends at home", "out of scope"),
     ("My grandmother bakes the best cake on Fridays", "out of scope"),
     ("Oil prices fell sharply as demand worries grew", "business")]
tr, y = load_split("train", 5000)
base = Pipeline([("t", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)), ("c", LinearSVC())]).fit([preprocess_baseline(t) for t in tr], y)
imp = TopicClassifier(); rows = []
for t, truth in S:
    d = base.decision_function([preprocess_baseline(t)])[0]; e = np.exp(d - d.max()); p = e / e.sum()
    r = imp.predict(t)
    rows.append({"text": t, "expected": truth, "baseline": ("Uncertain / out of scope" if p.max() < 0.45 else base.classes_[p.argmax()]), "baseline_conf": f"{p.max():.0%}",
                 "improved": r["label"], "improved_conf": f"{r['confidence']:.0%}"})
df = pd.DataFrame(rows); df.to_csv(os.path.join(RESULTS_DIR, "example_sentences.csv"), index=False)
print(df.drop(columns="text").to_string())
