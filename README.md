# Predict Customer Churn

- Project: **Predict Customer Churn** (Udacity ML DevOps Engineer Nanodegree)
- Repository platform used: **GitHub workflow**

## Project Description

This project refactors a churn-analysis notebook into a production-style Python pipeline.
The pipeline predicts whether a credit-card customer is likely to churn based on account,
transaction, and customer profile features.

The end-to-end machine-learning flow includes:

- data import and validation
- exploratory data analysis (EDA)
- train/test split before fitting categorical feature encodings
- model training and prediction
- model evaluation and artifact persistence

Two models are trained:

- `RandomForestClassifier`
- `LogisticRegression`

## Files and Data Description

### Main Files

- `churn_library.py`  
  Contains the full ML pipeline functions for EDA, feature engineering, model training,
  model evaluation, and saving artifacts.

- `churn_script_logging_and_tests.py`  
  Contains test functions for every major pipeline function with assertion-based checks
  and logging to a file.

- `churn_notebook.ipynb`  
  Original exploratory notebook that this project was refactored from.

- `project-instruction.txt`  
  Project requirements and implementation guidance.

- `Sequence diagram.md`  
  Function call flow and expected function behavior.

- `project-code validation.txt`  
  Validation criteria used to verify this implementation.

### Data

- `data/bank_data.csv`  
  Source dataset with customer attributes and churn signal (`Attrition_Flag`).

## Environment Setup

1. Create virtual environment:

```bash
python -m venv .venv-set
```

2. Activate it (PowerShell):

```bash
.\.venv-set\Scripts\Activate.ps1
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Files

### 1. Run the Pipeline

```bash
python churn_library.py
```

This command runs the complete churn workflow: EDA, feature engineering, training,
evaluation, and output generation.

### 2. Run Tests and Logging

```bash
python churn_script_logging_and_tests.py
```

This command runs the tests using fresh temporary artifact directories and writes test status
to `logs/churn_library.log`. Failures log the exception and exit nonzero. Tests do not
overwrite the models or plots from the pipeline.

### Predict on new customers

The pipeline saves each category's training-set churn rate. Missing or unseen categories use
the overall training churn rate. Use the encoder and model from the same pipeline run:

```python
import joblib
from churn_library import CATEGORY_COLUMNS, KEEP_COLUMNS, encoder_helper

encoder = joblib.load("models/churn_encoder.pkl")
model = joblib.load("models/rfc_model.pkl")
# customers is a dataframe with the original predictor columns; no churn label is needed.
features = encoder_helper(customers, CATEGORY_COLUMNS, "Churn", encoder)
predictions = model.predict(features[KEEP_COLUMNS])
```

## Output Locations

After successful execution, outputs are saved to:

- EDA images: `images/eda/`
- Evaluation images: `images/results/`
- Trained models: `models/`
- Log file: `logs/churn_library.log`

## Expected Outputs

Minimum expected files include:

- Models:
  - `models/rfc_model.pkl`
  - `models/logistic_model.pkl`
  - `models/churn_encoder.pkl` (training statistics for inference)

- EDA images (examples):
  - `images/eda/churn_distribution.png`
  - `images/eda/customer_age_distribution.png`
  - `images/eda/marital_status_distribution.png`
  - `images/eda/total_trans_ct_distribution.png`
  - `images/eda/correlation_heatmap.png`

- Evaluation images:
  - `images/results/rf_classification_report.png`
  - `images/results/lr_classification_report.png`
  - `images/results/roc_curve.png`
  - `images/results/feature_importances.png`

- Logs:
  - `logs/churn_library.log`
