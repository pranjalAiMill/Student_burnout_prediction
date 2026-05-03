"""
evaluate.py  (inside train/ folder)
=====================================
PURPOSE: Tests how well our trained model performs on students it has
         NEVER seen before (the test set = 20% of all students).

BEGINNER EXPLANATION — WHY DO WE EVALUATE?
  After training, the model has learned patterns. But has it truly
  learned to GENERALISE, or has it just memorised the training examples?
  We test it on 100 "new" students (the test set) to find out.

METRICS EXPLAINED (very simply):

  Accuracy:
    "Out of 100 students, how many did we classify correctly?"
    Example: 85% accuracy = we got 85 right, 15 wrong.
    PROBLEM: If 70 students are healthy, always saying "healthy"
             gives 70% accuracy but detects 0 burnout cases!
             So accuracy alone is misleading here.

  Precision:
    "Of all the students we FLAGGED as burnout, how many actually were?"
    High precision = fewer false alarms.
    Example: 0.80 precision = 80% of our burnout flags were real.

  Recall (most important for us!):
    "Of all the TRUE burnout students, how many did we CATCH?"
    High recall = we miss fewer real burnout cases.
    Example: 0.75 recall = we caught 75% of actual burnout students.
    For early warning systems, recall matters most — missing a student
    in crisis is worse than a false alarm.

  F1-score:
    The balance between precision and recall.
    F1 = 0 means one of them is 0 (failure).
    F1 = 1 means both precision and recall are perfect.

  AUC-ROC:
    "How well can the model RANK burnout students above healthy ones?"
    0.5 = random guessing, 1.0 = perfect ranking.
    AUC is useful because it doesn't depend on the threshold.

  Confusion Matrix:
    A 2×2 table showing exactly what the model got right/wrong:
      TN (True Negative)  = correctly said "not burnout" ✅
      FP (False Positive) = wrongly said "burnout"        ⚠️ false alarm
      FN (False Negative) = missed a real burnout!        ❌ most costly
      TP (True Positive)  = correctly caught burnout      ✅

THRESHOLD FIX EXPLAINED:
  The model outputs a probability like 0.35.
  Old code used threshold=0.50, meaning it only flagged students
  with probability > 0.50 as burnout. Since burnout is rare and
  the model is cautious, most predictions were below 0.50, resulting
  in ZERO detected burnout cases (F1=0, Recall=0).

  Fix: lower threshold to 0.30. This means: if the model thinks
  there's even a 30% chance of burnout, flag the student.
  This is appropriate for an early-warning system where catching
  real cases matters more than avoiding false alarms.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
from models.burnout_model import BurnoutModel

X_test = np.load("data/X_test_scaled.npy")
y_test = np.load("data/y_test.npy")

model = BurnoutModel(dropout=0.0)
model.load_state_dict(torch.load("burnout_model.pt", weights_only=True))
model.eval()

with torch.no_grad():
    outputs, _, _ = model(torch.tensor(X_test, dtype=torch.float32))
    probs = outputs.squeeze().numpy()

print(f"Probability distribution:")
print(f"  Min: {probs.min():.3f}  Max: {probs.max():.3f}  Mean: {probs.mean():.3f}")

THRESHOLD = 0.35
preds = (probs > THRESHOLD).astype(int)

accuracy  = accuracy_score(y_test, preds)
precision = precision_score(y_test, preds, zero_division=0)
recall    = recall_score(y_test, preds, zero_division=0)
f1        = f1_score(y_test, preds, zero_division=0)
auc       = roc_auc_score(y_test, probs)
cm        = confusion_matrix(y_test, preds)

print("=" * 50)
print("         Model Evaluation Results")
print("=" * 50)
print(f"  Threshold  : {THRESHOLD}")
print(f"  Test set   : {len(y_test)} students")
print(f"  Actual burnout: {int(y_test.sum())}")
print("-" * 50)
print(f"  Accuracy  : {accuracy:.4f}")
print(f"  Precision : {precision:.4f}")
print(f"  Recall    : {recall:.4f}  ★ most important")
print(f"  F1-score  : {f1:.4f}")
print(f"  AUC-ROC   : {auc:.4f}")
print("-" * 50)
print("  Confusion Matrix:")
print(f"    TN={cm[0,0]}  FP={cm[0,1]}")
print(f"    FN={cm[1,0]}  TP={cm[1,1]}")
print("=" * 50)
print(classification_report(y_test, preds, target_names=["Healthy", "Burnout"], zero_division=0))
print("\nNext step: run  python train/early_warning.py")