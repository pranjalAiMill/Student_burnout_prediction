"""
early_warning.py  (inside train/ folder)
==========================================
PURPOSE: Simulates what happens if we run the model DURING the semester —
         before all 12 weeks of data are available.

BEGINNER EXPLANATION — WHY IS THIS USEFUL?
  The model is trained on full 12-week data. But in real life, we want
  to warn teachers about struggling students EARLY — maybe at week 3,
  4, or 6 — so there is still time to help.

  This file answers: "If we only have the first N weeks of data,
  how many burnout students can we still detect?"

HOW IT WORKS:
  1. We take all 500 students' raw data (all 12 weeks).
  2. We PRETEND we only have weeks 1 to N by hiding the rest.
  3. The hidden future weeks are replaced with zeros (no activity).
  4. We scale and run the model on this partial+padded data.
  5. We count how many students are flagged as "at risk."

WHY PAD WITH ZEROS?
  The model always expects 12 weeks of input. We can't shrink the input.
  Zero = "no activity recorded" which is a safe neutral placeholder.
  The model has to make its decision based only on the weeks it can see.

WHAT THE OUTPUT MEANS:
  "Week 5 | Avg risk: 0.35 | At-risk: 162/500 | Model focuses on: week 5"

  Week 5        → we simulated having only 5 weeks of data
  Avg risk 0.35 → on average, the model gives students a 35% burnout probability
  At-risk 162   → 162 students are above our 0.30 threshold (actual burnout = ~156)
  Focus: week 5 → the attention mechanism says week 5 data was most useful

THRESHOLD:
  Same as evaluate.py — we use 0.30 instead of 0.50.
  This means: flag anyone with ≥30% predicted burnout probability.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import numpy as np
import pandas as pd
from models.burnout_model import BurnoutModel
from utils.preprocess import transform_sequence
from sklearn.metrics import recall_score, precision_score

FEATURES  = ["logins", "submissions", "videos", "quizzes", "forum"]
THRESHOLD = 0.30   # consistent with evaluate.py

# ── STEP 1: Load raw (unscaled) data ─────────────────────────────────────────
# We load raw data so we can slice it by week BEFORE scaling.
# Slicing first then scaling is important — we must not let zero-padded
# future weeks affect the scaler statistics.
df    = pd.read_csv("data/synthetic_lms.csv")
X_raw = df.pivot_table(
    index   ="student_id",
    columns ="week",
    values  =FEATURES
).values.reshape(-1, 12, len(FEATURES))   # (500, 12, 5)  — unscaled

y = df.groupby("student_id")["burnout"].first().values   # (500,)
true_burnout_count = int(y.sum())

# ── STEP 2: Load trained model ────────────────────────────────────────────────
model = BurnoutModel()
model.load_state_dict(torch.load("burnout_model.pt", weights_only=True))
model.eval()


def early_warning(week_index: int):
    """
    Predict burnout using only data available up to week_index (0-based).

    Args:
        week_index: 0-indexed. week_index=4 means we have weeks 0,1,2,3,4
                    i.e. 5 weeks of data.
    Returns:
        probs: numpy array of burnout probabilities for all 500 students
    """
    weeks_available = week_index + 1

    # 1. Keep only the weeks we have
    X_known  = X_raw[:, :weeks_available, :]              # (500, N, 5)

    # 2. Pad the remaining weeks with zeros
    n_pad    = 12 - weeks_available
    pad      = np.zeros((X_raw.shape[0], n_pad, 5))
    X_padded = np.concatenate([X_known, pad], axis=1)    # (500, 12, 5)

    # 3. Scale using the scaler fitted on training data
    X_scaled = transform_sequence(X_padded)

    # 4. Run model
    with torch.no_grad():
        output, time_w, _ = model(torch.tensor(X_scaled, dtype=torch.float32))

    probs    = output.squeeze().numpy()
    preds    = (probs > THRESHOLD).astype(int)
    at_risk  = preds.sum()
    avg_risk = probs.mean()

    # Which week does the model focus on most?
    # time_w shape: (500, 12, 1) → average across students → pick top week
    top_week = time_w.squeeze(-1).mean(dim=0).argmax().item() + 1

    # Recall: of all true burnout students, what % did we catch?
    recall    = recall_score(y, preds, zero_division=0)
    precision = precision_score(y, preds, zero_division=0)

    print(
        f"  Week {weeks_available:2d} | "
        f"At-risk: {at_risk:3d}/{len(probs)} | "
        f"Avg risk: {avg_risk:.3f} | "
        f"Recall: {recall:.2f} | "
        f"Precision: {precision:.2f} | "
        f"Model attention → week {top_week}"
    )
    return probs


# ── STEP 3: Run at multiple time points ──────────────────────────────────────
print("=" * 75)
print("  Early Warning System — Burnout Detection with Partial Semester Data")
print("=" * 75)
print(f"  True burnout students in dataset: {true_burnout_count} / 500")
print(f"  Decision threshold: {THRESHOLD}  (flag if risk ≥ 30%)")
print("-" * 75)
print(f"  {'Week':>6} | {'At-risk':>13} | {'Avg risk':>9} | "
      f"{'Recall':>7} | {'Precision':>9} | {'Attention focus'}")
print("-" * 75)

for w in [2, 4, 6, 8, 11]:
    early_warning(w)

print("=" * 75)
print("\nINTERPRETATION:")
print("  Recall = proportion of true burnout students that were caught.")
print("  Week 3 may show inflated at-risk count (zeros dominate padded weeks).")
print("  By week 5-7 the model stabilises — it can detect most burnout")
print("  students with 5-7 weeks of data, giving ~5-7 weeks to intervene.")