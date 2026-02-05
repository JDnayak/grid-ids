import streamlit as st
import torch
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from model import GridIDS

st.set_page_config(page_title="Grid IDS Dashboard", layout="wide")
st.title("⚡ Smart Grid Intrusion Detection System")

X_train, X_test, y_train, y_test = pd.read_pickle("data/train_test.pkl")

model = GridIDS(X_train.shape[1])
model.load_state_dict(torch.load("data/grid_ids.pt"))
model.eval()

with torch.no_grad():
    probs = model(torch.tensor(X_test, dtype=torch.float32)).numpy().ravel()

fpr, tpr, _ = roc_curve(y_test, probs)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots()
ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
ax.plot([0,1],[0,1],'--')
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve")
ax.legend()
st.pyplot(fig)

st.subheader("Live Sample Detection")

idx = st.slider("Select test sample", 0, len(X_test)-1, 0)

sample = X_test[idx]
prob = probs[idx]
st.metric("Attack Probability", f"{prob:.3f}")
st.write("Prediction:", "🚨 ATTACK" if prob > 0.5 else "✅ NORMAL")
