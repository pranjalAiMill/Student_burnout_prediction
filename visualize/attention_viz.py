"""
attention_viz.py  (inside visualize/ folder)
=============================================
PURPOSE: Creates graphs that SHOW which weeks and which activities
         the model paid most attention to when making its predictions.

BEGINNER EXPLANATION — WHY IS THIS IMPORTANT?
  Without this, our model is a "black box" — it gives a prediction
  but we don't know WHY. Visualising attention makes it explainable.

  This is especially important for showing to teachers/educators:
  "The model isn't just guessing — it focuses on specific weeks
  and specific activities that are genuinely linked to burnout."

TWO GRAPHS PRODUCED:
  Graph 1 — Time Attention:
    A bar chart with 12 bars (one per week).
    A tall bar at week 8 means: "the model found week 8 most useful
    for predicting burnout." This makes sense — mid-to-late semester
    is when burnout behavioural patterns become most visible.

  Graph 2 — Feature Attention:
    A bar chart with 5 bars (one per feature: logins, submissions, etc.)
    A tall bar for "submissions" means: "the model thinks submission
    behaviour is the strongest signal of burnout."

HOW WE GET THE ATTENTION WEIGHTS:
  We pass test students through the model.
  Along with predictions, the model also returns:
    time_w   — how much attention it paid to each week
    feat_w   — how much attention it paid to each feature
  We average across all test students to get overall importance.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import numpy as np
import matplotlib.pyplot as plt
from models.burnout_model import BurnoutModel

FEATURES = ["Logins", "Submissions", "Videos", "Quizzes", "Forum"]

# ── STEP 1: Load scaled test data and model ───────────────────────────────────
X_test = np.load("data/X_test_scaled.npy")   # shape: (100, 12, 5)
y_test = np.load("data/y_test.npy")

model = BurnoutModel()
model.load_state_dict(torch.load("burnout_model.pt", weights_only=True))
model.eval()

# ── STEP 2: Run all test students through the model ───────────────────────────
X_tensor = torch.tensor(X_test, dtype=torch.float32)
with torch.no_grad():
    preds, time_w, feat_w = model(X_tensor)

probs = preds.squeeze().numpy()

# ── STEP 3: Separate burnout and healthy students ─────────────────────────────
burnout_idx = np.where(y_test == 1)[0]
healthy_idx = np.where(y_test == 0)[0]

# Average time attention across ALL test students
# time_w shape: (100, 12, 1) → squeeze → (100, 12) → mean over students → (12,)
avg_time_all      = time_w.squeeze(-1).mean(dim=0).numpy()
avg_time_burnout  = time_w[burnout_idx].squeeze(-1).mean(dim=0).numpy()
avg_time_healthy  = time_w[healthy_idx].squeeze(-1).mean(dim=0).numpy()

# Average feature attention across all students and weeks
# feat_w shape: (100, 12, 5) → mean over students AND weeks → (5,)
avg_feat_all     = feat_w.mean(dim=(0, 1)).numpy()
avg_feat_burnout = feat_w[burnout_idx].mean(dim=(0, 1)).numpy()

# ── STEP 4: Plot ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Attention Weights — What the Model Focuses On", fontsize=14, y=1.02)

weeks = [f"Wk {i+1}" for i in range(12)]
colors_all     = ["#3B8BD4"] * 12
colors_burnout = ["#E8593C"] * 12

# ── Graph 1: Time Attention ───────────────────────────────────────────────────
ax1 = axes[0]
x   = np.arange(12)
w   = 0.35

bars1 = ax1.bar(x - w/2, avg_time_all,     w, label="All students",     color="#3B8BD4", alpha=0.85)
bars2 = ax1.bar(x + w/2, avg_time_burnout, w, label="Burnout students", color="#E8593C", alpha=0.85)

ax1.set_title("Time Attention\n(Which weeks does the model focus on?)", fontsize=11)
ax1.set_xlabel("Week")
ax1.set_ylabel("Average attention weight")
ax1.set_xticks(x)
ax1.set_xticklabels(weeks, rotation=45, ha="right")
ax1.legend()
ax1.grid(axis="y", alpha=0.3)

# Annotate highest bar
top_week = np.argmax(avg_time_burnout)
ax1.annotate(
    f"Peak: week {top_week+1}",
    xy=(top_week + w/2, avg_time_burnout[top_week]),
    xytext=(top_week + w/2 - 1.5, avg_time_burnout[top_week] + 0.01),
    arrowprops=dict(arrowstyle="->", color="black"),
    fontsize=9
)

# ── Graph 2: Feature Attention ────────────────────────────────────────────────
ax2 = axes[1]
feature_colors = ["#3B8BD4", "#E8593C", "#1D9E75", "#EF9F27", "#A855F7"]

bars = ax2.bar(FEATURES, avg_feat_burnout, color=feature_colors, alpha=0.85)
ax2.set_title("Feature Attention (Burnout Students)\n(Which activities signal burnout most?)", fontsize=11)
ax2.set_xlabel("Activity type")
ax2.set_ylabel("Average attention weight")
ax2.grid(axis="y", alpha=0.3)

# Add value labels on top of each bar
for bar in bars:
    height = bar.get_height()
    ax2.text(
        bar.get_x() + bar.get_width() / 2.,
        height + 0.002,
        f"{height:.3f}",
        ha="center", va="bottom", fontsize=9
    )

plt.tight_layout()
plt.savefig("visualize/attention_weights.png", dpi=150, bbox_inches="tight")
print("✅ Saved visualize/attention_weights.png")
plt.show()

# ── STEP 5: Print text summary ────────────────────────────────────────────────
print("\nTime Attention Summary (averaged over burnout students):")
for i, w_val in enumerate(avg_time_burnout):
    bar = "█" * int(w_val * 500)
    print(f"  Week {i+1:2d}: {w_val:.4f}  {bar}")

print("\nFeature Attention Summary (burnout students):")
for feat, w_val in zip(FEATURES, avg_feat_burnout):
    bar = "█" * int(w_val * 500)
    print(f"  {feat:12s}: {w_val:.4f}  {bar}")

print("\nINTERPRETATION:")
print(f"  Most important week    : Week {np.argmax(avg_time_burnout)+1}")
print(f"  Most important feature : {FEATURES[np.argmax(avg_feat_burnout)]}")
print("  These are the signals the model learned to associate with burnout.")