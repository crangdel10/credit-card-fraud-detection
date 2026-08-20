# Credit Card Fraud Detection

Coding from **Report on Mini Project.pdf** (DTU B.Tech Software Engineering, Dec 2024).

Author: Choeing Rangdel (2K22/SE/50)  
Supervisor: Dr. Rahul

Compare **KNN (k=3 and k=7)**, **Naive Bayes**, **Logistic Regression**, and **SVM** on the Kaggle European card dataset (70/30 train/test).

Reported accuracies (Weka/R averages in the PDF):

| Model | Accuracy |
| --- | --- |
| KNN k=3 | 99.89% |
| KNN k=7 | 99.88% |
| Naive Bayes | 97.76% |
| Logistic Regression | 99.92% |
| SVM | 99.94% (best) |

## Files

- `Credit Card Fraud Detection.ipynb` — original notebook
- `train.py` — same four families in Python (sklearn)
- `analysis.R` — KNN, Naive Bayes, logistic regression (SVM was Weka-only in the report)
- `data/README.md` — dataset notes

The full Kaggle CSV is on the repo **Releases** page (`kaggle-data`), not in git. `train.py` downloads it on first run.

## Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
```
