import torch
import pandas as pd
from model import GridIDS

X_train, X_test, y_train, y_test = pd.read_pickle("data/train_test.pkl")
scaler = pd.read_pickle("data/scaler.pkl")

stress = pd.read_csv("data/stress_features.csv")

X_stress = stress.drop(columns=["label","time","bus"])
X_stress = scaler.transform(X_stress)

model = GridIDS(X_stress.shape[1])
model.load_state_dict(torch.load("data/grid_ids.pt"))
model.eval()

with torch.no_grad():
    probs = model(torch.tensor(X_stress, dtype=torch.float32)).numpy().ravel()

print("Stress attack detection rate:", (probs > 0.5).mean())
print("Min prob:", probs.min(), "Max prob:", probs.max())
