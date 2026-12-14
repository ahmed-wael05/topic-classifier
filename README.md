# 📰 News Topic Classifier

Text-classification project: predicts the topic of a news text — **world / sports / business / sci-tech** — and tells you how confident it is and *why*.
Trained on **120,000 real news articles** ([AG News](https://github.com/mhjabreel/CharCnn_Keras)), tested on the official **7,600-article test set**.

| | Baseline (original project) | Improved |
|---|---|---|
| Training data | 20,000 (sample) | 120,000 (full) |
| Accuracy | 90.67% | **92.32%** |
| Precision / Recall / F1 (macro) | 0.906 / 0.907 / 0.906 | **0.923 / 0.923 / 0.923** |
| Confidence score | softmax of SVM scores (not a probability) | calibrated probabilities |
| Out-of-scope handling | probability threshold only | probability **+ evidence margin** |
| Interface | terminal | **web app (Streamlit)** + notebook widget |

## Quick start
```bash
pip install -r requirements.txt
python src/train.py          # downloads the data, trains baseline + improved, writes results/ and models/model.joblib (~4 min)
streamlit run app.py         # opens the web interface
python src/predict.py "Egypt won the match 2-1 after a penalty in extra time"   # command line
```
**Google Colab:** upload `Topic1_Classifier.ipynb` and press *Runtime → Run all* (it downloads the data itself; the new part takes ~3 minutes).

## Project layout
```
Topic1_Classifier.ipynb   the notebook: original baseline + "Phase 2" (full data, comparison, metrics, interface)
app.py                    web interface (3 tabs: classify text / classify CSV / model performance)
src/common.py             data loading + preprocessing (baseline & improved)
src/train.py              baseline vs improved, metrics, plots, saves the model
src/predict.py            TopicClassifier class (probabilities, keywords, "Uncertain" rule)
src/compare_examples.py   baseline vs improved on hand-written sentences
src/reject_option.py      coverage vs accuracy when the model may abstain
baseline/                 the original script and notebook, untouched
results/                  CSVs, confusion matrices, charts, full training log
docs/                     reports (Arabic + English PDF) and UI screenshots
```

## Results (test set, 7,600 articles)
Step-by-step (`results/step_by_step.csv`): baseline 90.67% → +full data 92.63% → +light cleaning 92.84% → tuned C 92.82% → calibrated final 92.32%.
Per-class precision/recall/F1, confusion matrices, learning curve and error analysis are in `results/` and in `docs/`.

## Known limitations
* Closed-set: it only knows 4 topics; off-topic text can still get a confident answer, so the app abstains when evidence is weak (on 12.6% of real test articles, raising accuracy on the rest from 92.3% to 95.8%).
* English only; AG News is news from ~2004, so modern vocabulary may be misread.
* Most errors are business ↔ sci/tech (the topics genuinely overlap).
* Single train/test run, no multi-seed variance estimate.
