import torch
import pandas as pd
import numpy as np
from model import GridIDS

X_train, X_test, y_train, y_test = pd.read_pickle("data/train_test.pkl")
scaler = pd.read_pickle("data/scaler.pkl")

model = GridIDS(X_train.shape[1])
model.load_state_dict(torch.load("data/grid_ids.pt"))
model.eval()

# Only NORMAL samples
normal_idx = (y_train == 0).values
X_norm = X_train[normal_idx]

with torch.no_grad():
    probs = model(torch.tensor(X_norm, dtype=torch.float32)).numpy().ravel()

mu = probs.mean()
sigma = probs.std()

print("Normal prob mean:", mu)
print("Normal prob std:", sigma)

# 3-sigma rule
thr = mu + 3*sigma
np.save("data/adaptive_thr.npy", np.array([mu, sigma, thr]))

print("Adaptive threshold:", thr)
