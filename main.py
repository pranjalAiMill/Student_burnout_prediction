"""
main.py — Entry point and run guide
=====================================
Run the scripts in this exact order:

  1. python generate_data.py          ← create the fake student dataset
  2. python train/train.py            ← train the model
  3. python train/evaluate.py         ← check how well it works
  4. python train/early_warning.py    ← test early detection
  5. python visualize/attention_viz.py← see what the model focuses on
"""

print("=" * 55)
print("  Student Burnout Early Detection — Run Guide")
print("=" * 55)
print()
print("Run these scripts in order from the project root:")
print()
print("  Step 1: python generate_data.py")
print("          → Creates synthetic_lms.csv + train/test arrays")
print()
print("  Step 2: python train/train.py")
print("          → Trains the GRU+Attention model (20 epochs)")
print("          → Saves burnout_model.pt and scaler.pkl")
print()
print("  Step 3: python train/evaluate.py")
print("          → Tests model on unseen students")
print("          → Prints accuracy, recall, F1, AUC, confusion matrix")
print()
print("  Step 4: python train/early_warning.py")
print("          → Simulates predicting burnout at weeks 3,5,7,9,12")
print("          → Shows how early we can detect at-risk students")
print()
print("  Step 5: python visualize/attention_viz.py")
print("          → Creates bar charts of time & feature attention weights")
print("          → Shows WHICH weeks and activities the model focuses on")
print()
print("=" * 55)