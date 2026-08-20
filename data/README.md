# Data

The report uses the Kaggle **Credit Card Fraud Detection** set (European cardholders, September 2013):

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

284,807 transactions, 31 columns (`Time`, `V1`–`V28`, `Amount`, `Class`). `Class=1` is fraud.

`creditcard.csv` is gitignored (about 150 MB, over GitHub’s file limit).

Place it in the project root, either:

- copy `C:\Users\user\OneDrive\Desktop\Mini Project\creditcard.csv`, or
- `kaggle datasets download -d mlg-ulb/creditcardfraud` then unzip
