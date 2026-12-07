"""Tests and logging for the churn modeling pipeline.

Author: Arivudai Nambi
Date created: 2026-12-07
"""

import logging
import subprocess
import sys
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import pandas as pd
from matplotlib import image
from sklearn.ensemble import RandomForestClassifier

import churn_library as cls

LOG_FILE = Path("logs/churn_library.log")
EDA_FILES = (
    "churn_distribution.png", "customer_age_distribution.png", "marital_status_distribution.png",
    "total_trans_ct_distribution.png", "correlation_heatmap.png",
)
REPORT_FILES = ("rf_classification_report.png", "lr_classification_report.png")


def configure_logging():
    """Configure the CLI test log; takes no arguments and returns None."""
    LOG_FILE.parent.mkdir(exist_ok=True)
    logging.basicConfig(filename=LOG_FILE, level=logging.INFO, filemode="w", force=True,
                        format="%(asctime)s - %(levelname)s - %(message)s")


def logged(test):
    """Return a wrapper that logs the supplied test's outcome without swallowing failures."""
    @wraps(test)
    def run(*args, **kwargs):
        """Forward supplied arguments to the test and return its result."""
        logging.info("Running %s", test.__name__)
        try:
            result = test(*args, **kwargs)
        except Exception:
            logging.exception("FAILED: %s", test.__name__)
            raise
        logging.info("SUCCESS: %s", test.__name__)
        return result
    return run


@contextmanager
def fresh_outputs():
    """Take no arguments and yield isolated output paths for one artifact test."""
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        with patch.multiple(cls, EDA_DIR=root / "eda", RESULTS_DIR=root / "results",
                            MODELS_DIR=root / "models"):
            yield


def assert_pngs(directory, names):
    """Decode each named PNG in directory and require nonconstant pixels; return None."""
    for name in names:
        pixels = image.imread(Path(directory) / name)
        assert pixels.size and pixels[:, :, :3].min() < pixels[:, :, :3].max(), name


@logged
def test_import(import_data):
    """Check that the supplied import function returns populated bank data; return None."""
    frame = import_data(cls.DATA_PATH)
    assert not frame.empty and "Attrition_Flag" in frame


@logged
def test_import_failure():
    """Run the CLI with an empty CSV and verify its failure log; no inputs or return value."""
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        csv_path = root / cls.DATA_PATH
        csv_path.parent.mkdir()
        csv_path.touch()
        run = subprocess.run([sys.executable, str(Path(__file__).resolve())], cwd=root,
                             capture_output=True, text=True, check=False)
        assert run.returncode != 0
        log = (root / LOG_FILE).read_text()
        assert "ERROR - FAILED: test_import" in log and "EmptyDataError" in log


@logged
def test_directories():
    """Verify all output directories are created from scratch; no inputs or return value."""
    with fresh_outputs():
        cls.create_output_directories()
        assert all(Path(path).is_dir() for path in (cls.EDA_DIR, cls.RESULTS_DIR, cls.MODELS_DIR))


@logged
def test_eda(perform_eda):
    """Run the supplied EDA function and validate all fresh plots; return None."""
    with fresh_outputs():
        perform_eda(cls.import_data(cls.DATA_PATH))
        assert_pngs(cls.EDA_DIR, EDA_FILES)


@logged
def test_encoder_helper(encoder_helper):
    """Check the supplied encoder on known, unseen and missing categories; return None."""
    training = pd.DataFrame({"group": ["A", "A", "B"], "Churn": [0, 1, 1]})
    encoder = cls.fit_encoder(training, ["group"], "Churn")
    assert encoder["default"] == 2 / 3
    assert encoder["means"]["group"].to_dict() == {"A": 0.5, "B": 1.0}
    rows = pd.DataFrame({"group": ["A", "B", "new", None]})
    values = encoder_helper(rows, ["group"], "Churn", encoder)["group_Churn"]
    assert values.tolist() == [0.5, 1.0, 2 / 3, 2 / 3]


@logged
def test_perform_feature_engineering(perform_feature_engineering):
    """Flip only holdout labels and compare both feature matrices from the splitter; return None."""
    frame = cls.import_data(cls.DATA_PATH)
    frame["Churn"] = frame["Attrition_Flag"].ne("Existing Customer").astype(int)
    x_train, x_test, y_train, y_test = perform_feature_engineering(frame, "Churn")
    assert not x_train.empty and not x_test.empty
    assert x_train.index.equals(y_train.index) and x_test.index.equals(y_test.index)
    assert len(x_train) + len(x_test) == len(frame)
    assert x_train.index.intersection(x_test.index).empty
    frame.loc[y_test.index, "Churn"] = 1 - y_test
    changed_train, changed_test, _, changed_labels = perform_feature_engineering(frame, "Churn")
    pd.testing.assert_series_equal(changed_labels, 1 - y_test)
    pd.testing.assert_frame_equal(x_train, changed_train)
    pd.testing.assert_frame_equal(x_test, changed_test)


@logged
def test_classification_reports():
    """Check that both report images are newly generated; no inputs or return value."""
    labels = [0, 0, 1, 1]
    with fresh_outputs():
        cls.classification_report_image(labels, labels, labels, labels, labels, labels)
        assert_pngs(cls.RESULTS_DIR, REPORT_FILES)


@logged
def test_feature_importance():
    """Check the standalone importance plot on a fitted forest; no inputs or return value."""
    features = pd.DataFrame({"count": [1, 2, 4, 5], "age": [20, 40, 20, 40]})
    forest = RandomForestClassifier(n_estimators=5, random_state=42).fit(features, [0, 0, 1, 1])
    with TemporaryDirectory() as temporary:
        cls.feature_importance_plot(forest, features, Path(temporary) / "importance.png")
        assert_pngs(temporary, ["importance.png"])


@logged
def test_train_models(train_models):
    """Check the supplied trainer's fresh images and reload models for inference; return None."""
    frame = cls.import_data(cls.DATA_PATH)
    with fresh_outputs():
        cls.create_output_directories()
        encoder_path = cls.MODELS_DIR / "churn_encoder.pkl"
        splits = cls.perform_feature_engineering(frame, "Churn", encoder_path)
        train_models(*splits)
        holdout = splits[1]
        raw = frame.loc[holdout.index].drop(columns="Attrition_Flag")
        encoded = cls.encoder_helper(raw, cls.CATEGORY_COLUMNS, "Churn", joblib.load(encoder_path))
        pd.testing.assert_frame_equal(encoded[cls.KEEP_COLUMNS], holdout)
        for filename in ("logistic_model.pkl", "rfc_model.pkl"):
            model = joblib.load(cls.MODELS_DIR / filename)
            predictions = model.predict(encoded[cls.KEEP_COLUMNS])
            assert len(predictions) == len(raw) and set(predictions) == {0, 1}
        assert_pngs(cls.RESULTS_DIR, (*REPORT_FILES, "feature_importances.png", "roc_curve.png"))


if __name__ == "__main__":
    configure_logging()
    test_import(cls.import_data)
    test_import_failure()
    test_directories()
    test_eda(cls.perform_eda)
    test_encoder_helper(cls.encoder_helper)
    test_perform_feature_engineering(cls.perform_feature_engineering)
    test_classification_reports()
    test_feature_importance()
    test_train_models(cls.train_models)
    print("Tests completed successfully. Check logs/churn_library.log for details.")
