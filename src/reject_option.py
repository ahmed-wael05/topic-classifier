"""How much accuracy do we gain if the model may answer 'Uncertain'? (coverage vs accuracy on the test set)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import load_split, preprocess_light, RESULTS_DIR
from predict import TopicClassifier, CONFIDENCE_THRESHOLD, MARGIN_THRESHOLD
c = TopicClassifier(); te, y = load_split("test"); y = np.array(y)
clean = [preprocess_light(t) for t in te]
P = c.model.predict_proba(clean); pred = np.array(c.classes)[P.argmax(1)]
m = np.array([c.margin(t) for t in clean])
keep = (P.max(1) >= CONFIDENCE_THRESHOLD) & (m >= MARGIN_THRESHOLD)
rows = [{"setting": "answer everything", "coverage": 1.0, "accuracy_on_answered": (pred == y).mean()},
        {"setting": f"abstain if prob<{CONFIDENCE_THRESHOLD} or margin<{MARGIN_THRESHOLD}", "coverage": keep.mean(),
         "accuracy_on_answered": (pred[keep] == y[keep]).mean()}]
df = pd.DataFrame(rows).round(4); df.to_csv(os.path.join(RESULTS_DIR, "reject_option.csv"), index=False); print(df.to_string(index=False))
