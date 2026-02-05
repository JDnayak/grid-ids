import pandas as pd
import numpy as np

df = pd.read_csv("data/stress_raw.csv")
df = df.sort_values(["bus","time"])

for col in ["Vmag","Vang","P","Q"]:
    df[f"d{col}"] = df.groupby("bus")[col].diff().fillna(0)

df["Vdev"] = df["Vmag"] - 1.0
df["absVdev"] = df["Vdev"].abs()

df["spatial_dV"] = df.groupby("time")["Vmag"].transform(lambda x: x - x.mean())
df["power_residual"] = np.sqrt(df["P"]**2 + df["Q"]**2)
df["ang_energy"] = 0.5 * df["Vang"]**2

cols = [
    "time","bus","Vmag","Vang","P","Q",
    "dVmag","dVang","dP","dQ",
    "Vdev","absVdev","spatial_dV",
    "power_residual","ang_energy"
]

stress_feat = df[cols]
stress_feat["label"] = 1
stress_feat.to_csv("data/stress_features.csv", index=False)

print("Stress features:", stress_feat.shape)
