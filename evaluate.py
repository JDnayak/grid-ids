import torch
import pandas as pd
import joblib
from model import GridIDS

FEATURES = [
    "Vmag","Vang","P","Q",
    "dVmag","dVang","dP","dQ",
    "Vdev","absVdev","spatial_dV",
    "power_residual","ang_energy"
]

# Load scaler & test data
scaler = pd.read_pickle("data/scaler.pkl")
X_train, X_test, y_train, y_test = pd.read_pickle("data/train_test.pkl")

# Load model
model = GridIDS(X_train.shape[1])
model.load_state_dict(torch.load("data/grid_ids.pt"))
model.eval()

def detect(state_vector):
    df = pd.DataFrame([state_vector], columns=FEATURES)
    x = scaler.transform(df)
    x = torch.tensor(x, dtype=torch.float32)
    prob = model(x).item()
    return prob > 0.5, prob

# Simulate live stream from attack set
for i in range(10):
    sample = X_test[i]
    flag, score = detect(sample)
    print(f"Sample {i} → {'ATTACK' if flag else 'NORMAL'} (p={score:.3f})")
