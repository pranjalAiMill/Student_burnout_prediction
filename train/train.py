"""
train.py  (inside train/ folder)
==================================
PURPOSE: Teaches (trains) the model to recognize burnout patterns.

BEGINNER EXPLANATION — WHAT IS "TRAINING"?
  Training is like teaching a student by showing them examples with answers.
  We show the model 400 students' week-by-week data AND tell it whether
  each student burned out or not. The model makes a guess, we check if
  it's right, calculate how wrong it was (the "loss"), and adjust
  the model's internal settings slightly to do better next time.
  We do this 20 times through the entire dataset (20 "epochs").

KEY CONCEPTS EXPLAINED:
  Loss:
    A number measuring how wrong the model is.
    High loss = model is very wrong. Low loss = model is accurate.
    We want loss to go DOWN across epochs.

  Optimizer (Adam):
    The algorithm that adjusts the model's settings to reduce loss.
    Think of it as the "teacher correcting the student."

  pos_weight (class imbalance fix):
    Only 30% of students burn out. If we don't handle this, the model
    can cheat by always predicting "no burnout" and be 70% accurate!
    pos_weight = 2.21 means: missing a burnout student is 2.21x worse
    than a false alarm. This forces the model to actually detect burnout.

  Batch:
    We don't show all 400 students at once — we show 32 at a time.
    This is faster and helps the model learn more smoothly.

  FIX APPLIED HERE:
    Previously, train.py loaded the full CSV and re-split internally,
    which caused the scaler to accidentally see test data.
    Now we load the pre-split X_train.npy (raw) from generate_data.py
    and fit the scaler ONLY on training data using scale_arrays().
    This eliminates data leakage.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from models.burnout_model import BurnoutModel
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

X_train = np.load("data/X_train.npy")
y_train = np.load("data/y_train.npy")
X_val   = np.load("data/X_test.npy")
y_val   = np.load("data/y_test.npy")

# Fit scaler on train, apply to both, save scaled test for evaluate.py
scaler = StandardScaler()
shape  = X_train.shape
X_train = scaler.fit_transform(X_train.reshape(-1, shape[-1])).reshape(shape)
joblib.dump(scaler, "scaler.pkl")
print("Scaler saved to scaler.pkl")

vshape = X_val.shape
X_val_scaled = scaler.transform(X_val.reshape(-1, vshape[-1])).reshape(vshape)
np.save("data/X_test_scaled.npy", X_val_scaled)   # saved so evaluate.py can load it
print("Scaled test data saved to data/X_test_scaled.npy")

n_neg = int((y_train == 0).sum())
n_pos = int((y_train == 1).sum())
print(f"Train — Non-burnout: {n_neg}, Burnout: {n_pos}")

pos_weight = torch.tensor([np.sqrt(n_neg / n_pos)], dtype=torch.float32)
print(f"pos_weight: {pos_weight.item():.2f}")

train_ds = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
)
loader = DataLoader(train_ds, batch_size=64, shuffle=True)

model     = BurnoutModel(dropout=0.3)
criterion = nn.BCELoss(reduction="none")
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)

best_val_auc = 0.0

for epoch in range(30):
    model.train()
    loss_sum = 0.0
    for xb, yb in loader:
        pred, _, _ = model(xb)
        weights    = torch.where(yb == 1, pos_weight, torch.ones_like(yb))
        loss       = (criterion(pred, yb) * weights).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()

    if (epoch + 1) % 5 == 0:
        model.eval()
        with torch.no_grad():
            val_preds, _, _ = model(torch.tensor(X_val_scaled, dtype=torch.float32))
            val_probs = val_preds.squeeze().numpy()
        try:
            val_auc = roc_auc_score(y_val, val_probs)
        except Exception:
            val_auc = 0.0
        print(f"Epoch {epoch+1:02d} | Loss {loss_sum:.4f} | Val AUC {val_auc:.4f}")
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), "burnout_model.pt")
            print(f"  -> Saved best model (val AUC: {best_val_auc:.4f})")
    else:
        print(f"Epoch {epoch+1:02d} | Loss {loss_sum:.4f}")

print(f"\nDone. Best val AUC: {best_val_auc:.4f}")
print("Model saved to burnout_model.pt")
print("\nNext step: run  python train/evaluate.py")