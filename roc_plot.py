import torch
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from model import GridIDS

# Load data
X_train, X_test, y_train, y_test = pd.read_pickle("data/train_test.pkl")

# Load model
model = GridIDS(X_train.shape[1])
model.load_state_dict(torch.load("data/grid_ids.pt"))
model.eval()

with torch.no_grad():
    probs = model(torch.tensor(X_test, dtype=torch.float32)).numpy().ravel()

fpr, tpr, _ = roc_curve(y_test, probs)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Grid IDS ROC Curve")
plt.legend()
plt.grid(True)
plt.show()