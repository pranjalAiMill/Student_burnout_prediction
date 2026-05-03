"""
burnout_model.py  (inside models/ folder)
==========================================
PURPOSE: Defines the complete neural network model that predicts burnout.

BEGINNER EXPLANATION — HOW THE MODEL WORKS:
  The model is like an assembly line with 4 stations:

  STATION 1 — Feature Attention:
    The raw data (logins, submissions, etc.) comes in.
    The model decides: "which activities are most important?"
    It multiplies each feature by its importance score.
    Think of it as a filter: highlight what matters, dim what doesn't.

  STATION 2 — GRU (Gated Recurrent Unit):
    GRU is a type of memory network. It reads the student's data
    week by week, left to right (week 1 → week 2 → ... → week 12).
    At each step it "remembers" what happened in previous weeks.
    Output: a rich 32-number summary for EACH week.
    Why GRU and not simple neural network?
    Because simple networks forget earlier weeks. GRU keeps memory.

  STATION 3 — Time Attention:
    Now the model has 12 weekly summaries from GRU.
    It decides: "which WEEKS are most important?"
    It produces ONE final summary vector by weighted averaging.

  STATION 4 — Final Prediction:
    A single linear layer + sigmoid converts the summary to a
    probability between 0 and 1.
    Close to 1 → model thinks student WILL burn out
    Close to 0 → model thinks student is FINE

ARCHITECTURE DIAGRAM:
  Input (batch, 12, 5)
       ↓
  FeatureAttention → reweighted input (batch, 12, 5)
       ↓
  GRU              → weekly summaries (batch, 12, 32)
       ↓
  TimeAttention    → single context   (batch, 32)
       ↓
  Linear + Sigmoid → burnout probability (batch, 1)
"""

import torch
import torch.nn as nn
from models.attention import TimeAttention, FeatureAttention


class BurnoutModel(nn.Module):

    # def __init__(self, features=5, hidden=32):
    #     """
    #     Args:
    #         features: number of input features (5: logins, submissions,
    #                   videos, quizzes, forum)
    #         hidden:   GRU hidden size — how many numbers it uses internally
    #                   to represent its memory (32 is a good small size)
    #     """
    #     super().__init__()

    #     # Station 1: learn which features matter most
    #     self.feature_attn = FeatureAttention(features)

    #     # Station 2: read week-by-week and build memory
    #     self.gru = nn.GRU(features, hidden, batch_first=True)

    #     # Station 3: learn which weeks matter most
    #     self.time_attn = TimeAttention(hidden)

    #     # Station 4: final decision layer
    #     self.fc = nn.Linear(hidden, 1)

    # def forward(self, x):
    #     """
    #     Forward pass — data flows through all 4 stations.

    #     Args:
    #         x: raw input tensor, shape (batch_size, 12, 5)
    #            batch_size = how many students processed at once

    #     Returns:
    #         out:  burnout probability, shape (batch_size, 1)
    #               value between 0 and 1
    #         t_w:  time attention weights, shape (batch_size, 12, 1)
    #               tells us which weeks the model focused on
    #         f_w:  feature attention weights, shape (batch_size, 12, 5)
    #               tells us which features the model focused on
    #     """
    #     # Station 1: feature attention
    #     x, f_w = self.feature_attn(x)      # still (batch, 12, 5)

    #     # Station 2: GRU reads the sequence
    #     x, _   = self.gru(x)               # → (batch, 12, 32)

    #     # Station 3: time attention collapses weeks into one vector
    #     x, t_w = self.time_attn(x)         # → (batch, 32)

    #     # Station 4: predict burnout probability
    #     out = torch.sigmoid(self.fc(x))    # → (batch, 1), range [0,1]

    #     return out, t_w, f_w

    def __init__(self, features=5, hidden=32, dropout=0.0):
        super().__init__()
        self.feature_attn = FeatureAttention(features)
        self.gru = nn.GRU(features, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.time_attn = TimeAttention(hidden)
        self.fc = nn.Linear(hidden, 1)
 
    def forward(self, x):
        x, f_w = self.feature_attn(x)
        x, _   = self.gru(x)
        x      = self.dropout(x)
        x, t_w = self.time_attn(x)
        out    = torch.sigmoid(self.fc(x))
        return out, t_w, f_w