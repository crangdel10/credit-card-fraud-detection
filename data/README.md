# Data

Kaggle [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud?resource=download).

The full table is too large for a normal git push, so it is stored as a **GitHub Release** (`kaggle-data`): split gzip parts `creditcard.csv.gz.part00`–`part02`.

`python train.py` downloads those parts if they are missing, joins them, and loads the data.
