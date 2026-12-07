"""Core churn modeling pipeline for EDA, feature engineering, and training.

Author: Arivudai Nambi
Date created: 2026-12-07
"""

import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, classification_report
from sklearn.model_selection import train_test_split


EDA_DIR = "./images/eda"
RESULTS_DIR = "./images/results"
MODELS_DIR = "./models"
DATA_PATH = "./data/bank_data.csv"
CATEGORY_COLUMNS = [
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
]
NUMERIC_COLUMNS = [
    "Customer_Age",
    "Dependent_count",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
]
KEEP_COLUMNS = NUMERIC_COLUMNS + [f"{name}_Churn" for name in CATEGORY_COLUMNS]


def create_output_directories():
    """Create output directories used by the project.

    input:
            None
    output:
            None
    """
    os.makedirs(EDA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


def import_data(pth):
    """Return a dataframe for the csv found at pth.

    input:
            pth: a path to the csv
    output:
            df: pandas dataframe
    """
    return pd.read_csv(pth)


def perform_eda(df):
    """Perform EDA on df and save figures.

    input:
            df: pandas dataframe
    output:
            None
    """
    create_output_directories()

    work_df = df.copy()
    if "Churn" not in work_df.columns and "Attrition_Flag" in work_df.columns:
        work_df["Churn"] = work_df["Attrition_Flag"].apply(
            lambda value: 0 if value == "Existing Customer" else 1
        )

    plt.figure(figsize=(8, 6))
    work_df["Churn"].hist()
    plt.title("Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "churn_distribution.png"))
    plt.close()

    plt.figure(figsize=(8, 6))
    work_df["Customer_Age"].hist()
    plt.title("Customer Age Distribution")
    plt.xlabel("Customer Age")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "customer_age_distribution.png"))
    plt.close()

    plt.figure(figsize=(8, 6))
    (work_df["Marital_Status"].value_counts(
        normalize=True) * 100).plot(kind="bar")
    plt.title("Marital Status Distribution (%)")
    plt.xlabel("Marital Status")
    plt.ylabel("Percentage")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "marital_status_distribution.png"))
    plt.close()

    plt.figure(figsize=(8, 6))
    work_df["Total_Trans_Ct"].hist()
    plt.title("Total Transaction Count Distribution")
    plt.xlabel("Total Transaction Count")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "total_trans_ct_distribution.png"))
    plt.close()

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        work_df.corr(numeric_only=True),
        annot=False,
        cmap="coolwarm",
        linewidths=0.3,
    )
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, "correlation_heatmap.png"))
    plt.close()


def fit_encoder(training, category_lst, response):
    """Return per-column means and the overall mean of response in the training dataframe.

    category_lst selects the categorical columns whose means are learned.
    """
    return {
        "means": {name: training.groupby(name)[response].mean() for name in category_lst},
        "default": training[response].mean(),
    }


def encoder_helper(df, category_lst, response, encoder=None):
    """Encode categorical features with mean response per category value.

    input:
            df: pandas dataframe
            category_lst: list of categorical columns
            response: response column name
            encoder: fitted training statistics; omit only for labeled training data
    output:
            df: updated dataframe
    """
    if encoder is None:
        encoder = fit_encoder(df, category_lst, response)
    work_df = df.copy()
    for category in category_lst:
        if category not in work_df.columns:
            raise KeyError(f"Categorical column '{category}' is missing")

        work_df[f"{category}_{response}"] = (
            work_df[category].map(encoder["means"][category]).fillna(encoder["default"])
        )

    return work_df


def perform_feature_engineering(df, response, encoder_path=None):
    """Split dataset into train and test sets.

    input:
              df: pandas dataframe
              response: response column name
              encoder_path: optional destination for the fitted training encoder
    output:
              x_train: X training data
              x_test: X testing data
              y_train: y training data
              y_test: y testing data
    """
    features_df = df.copy()

    if response not in features_df.columns and "Attrition_Flag" in features_df.columns:
        features_df[response] = features_df["Attrition_Flag"].apply(
            lambda value: 0 if value == "Existing Customer" else 1
        )

    training, holdout = train_test_split(features_df, test_size=0.3, random_state=42)
    encoder = fit_encoder(training, CATEGORY_COLUMNS, response)
    columns = NUMERIC_COLUMNS + [f"{name}_{response}" for name in CATEGORY_COLUMNS]
    x_train = encoder_helper(training, CATEGORY_COLUMNS, response, encoder)[columns]
    x_test = encoder_helper(holdout, CATEGORY_COLUMNS, response, encoder)[columns]
    if encoder_path is not None:
        joblib.dump(encoder, encoder_path)
    return x_train, x_test, training[response], holdout[response]


def classification_report_image(
    y_train,
    y_test,
    y_train_preds_lr,
    y_train_preds_rf,
    y_test_preds_lr,
    y_test_preds_rf,
):
    """Save classification reports as images.

    input:
            y_train: training response values
            y_test: test response values
            y_train_preds_lr: training predictions from logistic regression
            y_train_preds_rf: training predictions from random forest
            y_test_preds_lr: test predictions from logistic regression
            y_test_preds_rf: test predictions from random forest
    output:
            None
    """
    create_output_directories()

    plt.rc("figure", figsize=(8, 6))
    plt.text(
        0.01,
        1.25,
        "Random Forest Train",
        {"fontsize": 12},
        fontproperties="monospace",
    )
    plt.text(
        0.01,
        1.05,
        classification_report(y_train, y_train_preds_rf),
        {"fontsize": 10},
        fontproperties="monospace",
    )
    plt.text(
        0.01,
        0.6,
        "Random Forest Test",
        {"fontsize": 12},
        fontproperties="monospace",
    )
    plt.text(
        0.01,
        0.4,
        classification_report(y_test, y_test_preds_rf),
        {"fontsize": 10},
        fontproperties="monospace",
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "rf_classification_report.png"))
    plt.close()

    plt.rc("figure", figsize=(8, 6))
    plt.text(
        0.01,
        1.25,
        "Logistic Regression Train",
        {"fontsize": 12},
        fontproperties="monospace",
    )
    plt.text(
        0.01,
        1.05,
        classification_report(y_train, y_train_preds_lr),
        {"fontsize": 10},
        fontproperties="monospace",
    )
    plt.text(
        0.01,
        0.6,
        "Logistic Regression Test",
        {"fontsize": 12},
        fontproperties="monospace",
    )
    plt.text(
        0.01,
        0.4,
        classification_report(y_test, y_test_preds_lr),
        {"fontsize": 10},
        fontproperties="monospace",
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "lr_classification_report.png"))
    plt.close()


def feature_importance_plot(model, x_data, output_pth):
    """Save feature importance plot.

    input:
            model: trained model object containing feature_importances_
            x_data: pandas dataframe of X values
            output_pth: path to store the figure
    output:
            None
    """
    importances = model.feature_importances_
    indices = importances.argsort()[::-1]

    plt.figure(figsize=(12, 6))
    plt.title("Feature Importances")
    plt.ylabel("Importance")
    plt.bar(range(x_data.shape[1]), importances[indices])
    plt.xticks(range(x_data.shape[1]), x_data.columns[indices], rotation=90)
    plt.tight_layout()
    plt.savefig(output_pth)
    plt.close()


def train_models(x_train, x_test, y_train, y_test):
    """Train models and save outputs.

    input:
            x_train: X training data
            x_test: X testing data
            y_train: y training data
            y_test: y testing data
    output:
            None
    """
    create_output_directories()

    random_forest_model = RandomForestClassifier(
        random_state=42, n_estimators=300)
    logistic_model = LogisticRegression(max_iter=1000, random_state=42, solver="liblinear")

    random_forest_model.fit(x_train, y_train)
    logistic_model.fit(x_train, y_train)

    y_train_preds_rf = random_forest_model.predict(x_train)
    y_test_preds_rf = random_forest_model.predict(x_test)

    y_train_preds_lr = logistic_model.predict(x_train)
    y_test_preds_lr = logistic_model.predict(x_test)

    classification_report_image(
        y_train,
        y_test,
        y_train_preds_lr,
        y_train_preds_rf,
        y_test_preds_lr,
        y_test_preds_rf,
    )

    plt.figure(figsize=(8, 6))
    axis = plt.gca()
    RocCurveDisplay.from_estimator(
        random_forest_model,
        x_test,
        y_test,
        ax=axis,
        name="Random Forest")
    RocCurveDisplay.from_estimator(
        logistic_model,
        x_test,
        y_test,
        ax=axis,
        name="Logistic Regression",
    )
    plt.title("ROC Curves")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"))
    plt.close()

    feature_importance_plot(
        random_forest_model,
        x_train,
        os.path.join(RESULTS_DIR, "feature_importances.png"),
    )

    joblib.dump(random_forest_model, os.path.join(MODELS_DIR, "rfc_model.pkl"))
    joblib.dump(logistic_model, os.path.join(MODELS_DIR, "logistic_model.pkl"))


if __name__ == "__main__":
    create_output_directories()

    data_frame = import_data(DATA_PATH)
    perform_eda(data_frame)

    x_train_data, x_test_data, y_train_data, y_test_data = perform_feature_engineering(
        data_frame, "Churn", os.path.join(MODELS_DIR, "churn_encoder.pkl")
    )
    train_models(x_train_data, x_test_data, y_train_data, y_test_data)
