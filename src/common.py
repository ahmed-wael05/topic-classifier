"""Shared helpers: data loading + text preprocessing (baseline and improved)."""
import html
import os
import re
import urllib.request

import pandas as pd

RANDOM_STATE = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")
AG_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/{}.csv"
LABEL_NAMES = {1: "world", 2: "sports", 3: "business", 4: "sci/tech"}


def download_ag_news():
    os.makedirs(DATA_DIR, exist_ok=True)
    for name in ("train", "test"):
        path = os.path.join(DATA_DIR, f"ag_news_{name}.csv")
        if not os.path.exists(path):
            print(f"Downloading AG News {name} set ...")
            urllib.request.urlretrieve(AG_URL.format(name), path)


def load_split(name, per_class=None):
    """Returns (texts, labels). Text = title + description. per_class=None -> whole file."""
    download_ag_news()
    df = pd.read_csv(os.path.join(DATA_DIR, f"ag_news_{name}.csv"),
                     header=None, names=["label", "title", "desc"])
    if per_class:
        df = df.groupby("label").sample(per_class, random_state=RANDOM_STATE)
    texts = (df["title"].fillna("") + ". " + df["desc"].fillna("")).map(html.unescape)
    return texts.tolist(), df["label"].map(LABEL_NAMES).tolist()


# ---------------- Baseline preprocessing (the original project) ----------------
STOP_WORDS = set("""
a an the and or but if of to in on at by for with from as is are was were be been being it its this that these those
he she they we you i his her their our your my me him them us do does did has have had will would can could should
may might must not no so than too very just about after before over under into out up down off again then there here
when where why how all any both each few more most other some such only own same s t during while because until
""".split())


def simple_stem(word):
    for suffix in ("ing", "edly", "ed", "ly", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def preprocess_baseline(text):
    """lowercase -> letters only -> remove stop-words -> crude stemming."""
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    return " ".join(simple_stem(w) for w in text.split() if w not in STOP_WORDS and len(w) > 1)


# ---------------- Improved preprocessing ----------------
def preprocess_light(text):
    """lowercase, keep digits/$/% info as tokens, keep every word (stop-words & negations carry signal).
    The TF-IDF + linear model learns which words matter, so we do not throw information away."""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)
    text = re.sub(r"\d+(\.\d+)?", lambda m: " <num> " if len(m.group()) > 4 else f" {m.group()} ", text)
    text = re.sub(r"[^a-z0-9<>$%\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
