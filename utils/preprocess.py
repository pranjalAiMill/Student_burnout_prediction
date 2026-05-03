"""
preprocess.py  (inside utils/ folder)
======================================
PURPOSE: Cleans and scales the student data so the model can learn from it.

BEGINNER EXPLANATION:
  Raw data has numbers like "logins = 12.4" and "forum posts = 0.8".
  The model struggles when features are on very different scales.
  Scaling (StandardScaler) converts all numbers to the same scale —
  roughly between -3 and +3 — so no single feature dominates.

  Think of it like converting temperatures from Fahrenheit to Celsius
  so you can compare them fairly with metric measurements.

TWO MAIN FUNCTIONS:
  load_data()         ← loads the CSV and scales it (used during training)
  scale_arrays()      ← scales pre-split numpy arrays (used in train.py)
  transform_sequence()← scales a raw array using the already-saved scaler
                        (used in early_warning.py for partial-week data)

IMPORTANT RULE — "fit only on training data":
  The scaler learns the average and spread of the data.
  We ONLY let it learn from training students, never test students.
  If we let it peek at test data, the model gets an unfair advantage
  and its test score becomes misleadingly high ("data leakage").
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler

FEATURES     = ["logins", "submissions", "videos", "quizzes", "forum"]
SCALER_PATH  = "scaler.pkl"


def load_data(path, fit_scaler=False):
    """
    Load the CSV, reshape it, and optionally fit+save the scaler.

    Args:
        path:       Path to synthetic_lms.csv
        fit_scaler: True = learn the scale from this data and save it.
                    False = load the previously saved scaler.
    Returns:
        X: shape (n_students, 12, 5) — scaled
        y: shape (n_students,)       — burnout labels 0/1
    """
    df = pd.read_csv(path)

    # Pivot: rows=student, columns=week, values=features
    # Result shape before reshape: (n_students, 12*5)
    X = df.pivot_table(
        index   ="student_id",
        columns ="week",
        values  =FEATURES
    ).values

    X = X.reshape(-1, 12, len(FEATURES))   # → (n_students, 12, 5)
    y = df.groupby("student_id")["burnout"].first().values

    flat = X.reshape(-1, len(FEATURES))    # flatten to 2D for scaler

    if fit_scaler:
        scaler = StandardScaler()
        flat   = scaler.fit_transform(flat)
        joblib.dump(scaler, SCALER_PATH)
        print(f"Scaler saved to {SCALER_PATH}")
    else:
        if not os.path.exists(SCALER_PATH):
            raise FileNotFoundError(
                f"Scaler not found at '{SCALER_PATH}'. "
                "Run train.py first to fit and save the scaler."
            )
        scaler = joblib.load(SCALER_PATH)
        flat   = scaler.transform(flat)

    X = flat.reshape(X.shape)
    return X, y


def scale_arrays(X_train_raw, X_test_raw):
    """
    Fit scaler on X_train ONLY, then transform both X_train and X_test.
    Saves the scaler to disk for later use.

    This is the CORRECT way to handle scaling with a pre-split dataset:
      - Scaler sees only training data statistics (mean, std)
      - Test data is transformed using those same training statistics
      - No data leakage

    Args:
        X_train_raw: shape (n_train, 12, 5) — raw unscaled
        X_test_raw:  shape (n_test, 12, 5)  — raw unscaled
    Returns:
        X_train_scaled, X_test_scaled — both same shape as inputs
    """
    scaler = StandardScaler()

    # Flatten to 2D, fit on train only, transform both
    train_flat = X_train_raw.reshape(-1, X_train_raw.shape[-1])
    test_flat  = X_test_raw.reshape(-1, X_test_raw.shape[-1])

    train_scaled = scaler.fit_transform(train_flat).reshape(X_train_raw.shape)
    test_scaled  = scaler.transform(test_flat).reshape(X_test_raw.shape)

    joblib.dump(scaler, SCALER_PATH)
    print(f"Scaler fitted on training data and saved to {SCALER_PATH}")

    return train_scaled, test_scaled


def transform_sequence(X_raw):
    """
    Scale a raw sequence using the already-saved scaler.
    Used by early_warning.py for padded/partial-week inputs.

    Args:
        X_raw: ndarray (n_students, weeks, 5) — raw, unscaled
    Returns:
        ndarray same shape, scaled
    """
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            f"Scaler not found at '{SCALER_PATH}'. Run train.py first."
        )
    scaler = joblib.load(SCALER_PATH)
    shape  = X_raw.shape
    return scaler.transform(X_raw.reshape(-1, shape[-1])).reshape(shape)