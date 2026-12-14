"""Load the trained model and predict the topic of any text (used by the GUI and the CLI)."""
import os
import sys

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODEL_DIR, preprocess_light

CONFIDENCE_THRESHOLD = 0.55   # probability below this -> "Uncertain / out of scope"
MARGIN_THRESHOLD = 0.70       # raw SVM evidence below this -> "Uncertain" (catches off-topic text the model is over-confident about)


class TopicClassifier:
    def __init__(self, path=os.path.join(MODEL_DIR, "model.joblib")):
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.metrics = bundle["metrics"]
        self.tfidf = self.model.named_steps["tfidf"]
        self.clf = self.model.named_steps["clf"]
        self.classes = list(self.clf.classes_)
        # average the linear weights of the calibrated SVMs -> used to explain predictions
        self.coef = np.mean([c.estimator.coef_ for c in self.clf.calibrated_classifiers_], axis=0)
        self.vocab = np.array(self.tfidf.get_feature_names_out())

    def keywords(self, clean, label, k=5):
        row = self.tfidf.transform([clean])
        idx = row.nonzero()[1]
        if len(idx) == 0:
            return []
        w = self.coef[self.classes.index(label)]
        contrib = row.toarray()[0][idx] * w[idx]
        order = np.argsort(contrib)[::-1][:k]
        return [(self.vocab[idx[i]], float(contrib[i])) for i in order if contrib[i] > 0]

    def margin(self, clean):
        """Strongest raw linear score of any topic: small when the text has little topic-specific vocabulary."""
        return float(max((self.tfidf.transform([clean]) @ self.coef.T).ravel()))

    def predict(self, text):
        clean = preprocess_light(text)
        if not clean:
            return {"label": "Uncertain / out of scope", "confidence": 0.0, "probs": {}, "keywords": []}
        probs = self.model.predict_proba([clean])[0]
        best = int(np.argmax(probs))
        label = self.classes[best]
        known = self.tfidf.transform([clean]).nnz           # how many known words/phrases we recognised
        m = self.margin(clean)
        uncertain = probs[best] < CONFIDENCE_THRESHOLD or m < MARGIN_THRESHOLD or known < 2
        return {"label": "Uncertain / out of scope" if uncertain else label,
                "best_guess": label, "margin": m, "confidence": float(probs[best]),
                "probs": {c: float(p) for c, p in zip(self.classes, probs)},
                "keywords": self.keywords(clean, label)}


if __name__ == "__main__":
    clf = TopicClassifier()
    for t in sys.argv[1:] or ["The striker scored a late goal in the final"]:
        r = clf.predict(t); print(f"{r['label']:<26} {r['confidence']:.0%}  {t}")
