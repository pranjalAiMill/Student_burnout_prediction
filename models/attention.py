"""
attention.py  (inside models/ folder)
=======================================
PURPOSE: Defines the two "attention" mechanisms used in the model.

BEGINNER EXPLANATION OF ATTENTION:
  Imagine you're reading a student's weekly report for 12 weeks.
  You don't give equal importance to every week — you focus MORE on
  the weeks where something interesting happened (sudden drop in logins,
  stopped submitting, etc.). That "focusing" is exactly what attention does.

  Our model has TWO types of attention:

  1. TIME ATTENTION (TimeAttention):
     "Which WEEKS matter most for predicting burnout?"
     Example: The model might learn that weeks 8-10 are the most
     critical — that's when burnout students really start dropping off.

  2. FEATURE ATTENTION (FeatureAttention):
     "Which ACTIVITIES matter most?"
     Example: maybe 'submissions' and 'logins' are better burnout signals
     than 'forum posts'. The model learns this automatically.

HOW SOFTMAX WORKS (used inside both classes):
  Softmax converts a list of numbers into percentages that add up to 1.
  Example: [3, 1, 2] → [0.67, 0.09, 0.24]
  So the model assigns each week/feature a "percentage of attention."
"""

import torch
import torch.nn as nn


class TimeAttention(nn.Module):
    """
    Decides HOW MUCH ATTENTION to pay to each week.

    Input:  GRU output — shape (batch, 12 weeks, 32 hidden units)
    Output: weighted sum across weeks → shape (batch, 32)
            attention weights         → shape (batch, 12, 1)

    The weights tell us: "week 1 gets 5% attention, week 8 gets 25%, ..."
    """

    def __init__(self, hidden):
        super().__init__()
        # A small linear layer that scores each week (32 → 1 score per week)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        # x shape: (batch_size, 12, 32)

        # Score each week: how important is it?
        scores = self.fc(x)                      # → (batch, 12, 1)

        # Convert scores to attention weights (percentages summing to 1)
        w = torch.softmax(scores, dim=1)         # → (batch, 12, 1)

        # Weighted sum: multiply each week's output by its attention weight
        # then add them all up → single summary vector
        context = torch.sum(w * x, dim=1)        # → (batch, 32)

        return context, w


class FeatureAttention(nn.Module):
    """
    Decides HOW MUCH ATTENTION to pay to each feature (login, videos, etc.)
    at EVERY week — not just one week.

    Input:  raw data — shape (batch, 12, 5)
    Output: reweighted data → same shape (batch, 12, 5)
            attention weights            → shape (batch, 12, 5)

    Example: if the model learns that 'submissions' is the best burnout
    signal, its weight will be high (e.g. 0.40) and 'forum' might be
    low (e.g. 0.08) every week.
    """

    def __init__(self, features):
        super().__init__()
        # Linear layer: maps 5 features → 5 importance scores
        self.fc = nn.Linear(features, features)

    def forward(self, x):
        # x shape: (batch_size, 12, 5)

        # Score each feature at each week
        scores = self.fc(x)                      # → (batch, 12, 5)

        # Convert to attention weights (5 weights per week, sum to 1)
        w = torch.softmax(scores, dim=2)         # → (batch, 12, 5)

        # Multiply original data by weights: amplify important features
        return x * w, w