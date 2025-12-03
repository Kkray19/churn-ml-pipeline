# Customer Churn ML Pipeline

End-to-end tabular machine learning project predicting customer churn from the Telco Customer Churn dataset. The goal is to demonstrate a clean workflow: data loading, preprocessing, model training, evaluation, and model persistence using scikit-learn pipelines.

## Tech Stack

* Python
* pandas, numpy
* scikit-learn
* matplotlib, seaborn
* joblib
* Jupyter Notebook

## Dataset

* **Source:** Telco Customer Churn (IBM sample from Kaggle)
* **Target column:** `Churn` (Yes/No)

## Project Structure

```text
churn-ml-pipeline/
  data/
    raw/
      telco_churn.csv      # original dataset (not in git by default)
    processed/             # placeholder for future use
  figures/
    roc_curve.png          # ROC curve for best model
    confusion_matrix.png   # confusion matrix for best model
  models/
    best_model.joblib      # saved scikit-learn pipeline
  notebooks/
    01_eda.ipynb           # exploratory data analysis
  src/
    __init__.py
    config.py              # paths and constants
    data_utils.py          # loading, splitting, preprocessing
    models.py              # model definitions and scoring
    train.py               # train, compare, and save best model
  README.md
  requirements.txt
  .gitignore
```

## Training Pipeline

1. Load raw CSV from `data/raw/telco_churn.csv`.
2. Split into features (`X`) and target (`y = Churn`).
3. Automatically:

   * Detect numeric vs. categorical columns.
   * Scale numeric features.
   * One-hot encode categorical features.
4. Train and compare:

   * Logistic Regression
   * Random Forest
5. Evaluate on a held-out test set using ROC AUC.
6. Save the best-performing model as a scikit-learn `Pipeline` (preprocessing + model).

### Current Results

On the Telco churn test split:

* **Best model:** Logistic Regression
* **ROC AUC:** ~0.84
* **Accuracy:** ~0.80

The repo also includes:

* `figures/roc_curve.png` – ROC curve for the best model
* `figures/confusion_matrix.png` – confusion matrix for churn vs non-churn

## How to Run

```bash
git clone https://github.com/<your-username>/churn-ml-pipeline.git
cd churn-ml-pipeline

python3 -m venv venv
source venv/bin/activate       # macOS / Linux
# venv\Scripts\activate        # Windows

pip install -r requirements.txt

# place Telco dataset at:
# data/raw/telco_churn.csv

python -m src.train
```

This prints ROC AUC and a classification report, and saves:

* `models/best_model.joblib`
* `figures/roc_curve.png`
* `figures/confusion_matrix.png`

## What I Learned

* How to structure an ML project with a clear `src/` layout.
* Using `ColumnTransformer` + `Pipeline` to tie preprocessing and models together.
* Evaluating models on a held-out test set using ROC AUC and classification reports.
* Saving trained models with `joblib` for later inference.
