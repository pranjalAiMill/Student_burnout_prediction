import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

np.random.seed(42)

NUM_STUDENTS = 5000
WEEKS = 12
FEATURES = ["logins", "submissions", "videos", "quizzes", "forum"]

rows = []

for student in range(NUM_STUDENTS):
    burnout = np.random.rand() < 0.3
    base = np.random.uniform(3, 20)          # wider base range = more variety

    # Student personality types add realistic variation
    personality = np.random.choice(["high_achiever", "average", "struggling"])
    if personality == "high_achiever":
        base *= 1.4
    elif personality == "struggling":
        base *= 0.7

    for week in range(WEEKS):
        if burnout:
            # Decay pattern: fast decayers, slow decayers, late decayers
            decay_type = np.random.choice(["fast", "slow", "late"], p=[0.3, 0.4, 0.3])
            if decay_type == "fast":
                factor = max(0.1, 1 - week * 0.10)
            elif decay_type == "slow":
                factor = max(0.2, 1 - week * 0.05)
            else:  # late — looks normal until week 7+
                factor = 1.0 if week < 7 else max(0.2, 1 - (week - 6) * 0.18)
            noise = np.random.normal(0, 2.0)
        else:
            # Non-burnout: stable, improving, or naturally variable
            stable_type = np.random.choice(["stable", "improving", "variable"])
            if stable_type == "improving":
                factor = 1 + week * 0.03
            elif stable_type == "variable":
                factor = 1.0 + np.random.normal(0, 0.15)
            else:
                factor = 1.0
            noise = np.random.normal(0, 1.2)

        activity = base * factor + noise

        rows.append({
            "student_id": student,
            "week": week,
            "logins":      max(0, round(activity, 2)),
            "submissions": max(0, round(activity * 0.6 + np.random.normal(0, 0.5), 2)),
            "videos":      max(0, round(activity * 0.8 + np.random.normal(0, 0.5), 2)),
            "quizzes":     max(0, round(activity * 0.5 + np.random.normal(0, 0.4), 2)),
            "forum":       max(0, round(activity * 0.3 + np.random.normal(0, 0.3), 2)),
            "burnout":     int(burnout)
        })

df = pd.DataFrame(rows)
df.to_csv("data/synthetic_lms.csv", index=False)

# Convert to tensors
X, y = [], []
for student_id, group in df.groupby("student_id"):
    group = group.sort_values("week")
    X.append(group[FEATURES].values)
    y.append(group["burnout"].iloc[0])

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

np.save("data/X_train.npy", X_train)
np.save("data/X_test.npy", X_test)
np.save("data/y_train.npy", y_train)
np.save("data/y_test.npy", y_test)

print("Data generated")
print(f"Total students : {NUM_STUDENTS}")
print(f"Total rows in CSV : {len(df)}  ({NUM_STUDENTS} students x {WEEKS} weeks)")
print(f"X_train : {X_train.shape}  ({X_train.shape[0]} students)")
print(f"X_test  : {X_test.shape}  ({X_test.shape[0]} students)")
burnout_count = int(y.sum())
print(f"Burnout / Non-burnout : {burnout_count} / {NUM_STUDENTS - burnout_count}")
print("\nNext step: run  python train/train.py")