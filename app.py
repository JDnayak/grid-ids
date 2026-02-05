from flask import Flask, render_template, send_file, request, jsonify
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import io
from model import GridIDS
from online_stats import OnlineStats

app = Flask(__name__)

# ---------------- LOAD DATA ----------------
X_train, X_test, y_train, y_test = pd.read_pickle("data/train_test.pkl")
scaler = pd.read_pickle("data/scaler.pkl")

model = GridIDS(X_train.shape[1])
model.load_state_dict(torch.load("data/grid_ids.pt"))
model.eval()

# ---------------- OFFLINE CALIBRATION ----------------
mu, sigma, _ = np.load("data/adaptive_thr.npy")
stats = OnlineStats(mu, sigma)

# ---------------- CACHE ROC ----------------
with torch.no_grad():
    probs = model(torch.tensor(X_test, dtype=torch.float32)).numpy().ravel()

fpr, tpr, _ = roc_curve(y_test, probs)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots()
ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
ax.plot([0,1],[0,1],'--')
ax.set_xlabel("FPR")
ax.set_ylabel("TPR")
ax.set_title("Grid IDS ROC Curve")
ax.legend()

ROC_IMAGE = io.BytesIO()
plt.savefig(ROC_IMAGE, format="png")
ROC_IMAGE.seek(0)
plt.close(fig)

# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/roc.png")
def roc_plot():
    return send_file(ROC_IMAGE, mimetype="image/png")

@app.route("/detect", methods=["POST"])
def detect():
    idx = int(request.form["idx"])
    sample = X_test[idx]

    with torch.no_grad():
        prob = model(torch.tensor(sample).float().unsqueeze(0)).item()

    # update normal envelope only for likely-normal points
    dynamic_thr = stats.mean + 2 * stats.std
    if prob < dynamic_thr:
        stats.update(prob)

    dynamic_thr = stats.mean + 2 * stats.std
    label = "ATTACK" if prob > dynamic_thr else "NORMAL"

    return jsonify({
        "prob": float(prob),
        "label": label,
        "thr": float(dynamic_thr),
        "mu": float(stats.mean),
        "sigma": float(stats.std)
    })

@app.route("/stream", methods=["POST"])
def stream():
    idx = int(request.form["idx"])

    # load raw grid data
    raw = pd.read_csv("data/grid_measurements.csv")

    row = raw.iloc[idx % len(raw)]

    return jsonify({
        "time": int(row["time"]),
        "Vmag": float(row["Vmag"]),
        "P": float(row["P"]),
        "Q": float(row["Q"]),
        "freq": 50 + 0.02 * np.sin(idx / 5)  # synthetic frequency
    })


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)
