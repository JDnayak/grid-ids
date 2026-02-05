import numpy as np
import pandas as pd


df = pd.read_csv("data/grid_measurements.csv")
df = df.sort_values(["bus", "time"]).reset_index(drop=True)



for col in ["Vmag", "Vang", "P", "Q"]:
    df[f"d{col}"] = df.groupby("bus")[col].diff().fillna(0)


df["Vdev"] = df["Vmag"] - 1.0
df["absVdev"] = df["Vdev"].abs()


neighbors = {
    0: [1],
    1: [0, 2],
    2: [1]
}

df["spatial_dV"] = 0.0

for i, row in df.iterrows():
    b = int(row["bus"])
    t = row["time"]
    Vb = row["Vmag"]

    neigh = neighbors[b]
    Vs = df[(df["bus"].isin(neigh)) & (df["time"] == t)]["Vmag"].values

    if len(Vs) > 0:
        df.at[i, "spatial_dV"] = abs(Vb - Vs.mean())
    else:
        df.at[i, "spatial_dV"] = 0.0


lines = [
    (0, 1, 0.02, 0.06),
    (1, 2, 0.08, 0.24)
]

n = df["bus"].nunique()
Y = np.zeros((n, n), dtype=complex)

for i, j, r, x in lines:
    z = complex(r, x)
    y = 1 / z
    Y[i, i] += y
    Y[j, j] += y
    Y[i, j] -= y
    Y[j, i] -= y

residuals = []

for t in sorted(df["time"].unique()):
    snap = df[df["time"] == t].sort_values("bus")

    V = snap["Vmag"].values * np.exp(1j * snap["Vang"].values)
    S = snap["P"].values + 1j * snap["Q"].values

    S_calc = V * np.conj(Y @ V)
    res = np.abs(S - S_calc)

    residuals.extend(res)

df["power_residual"] = residuals

df["ang_energy"] = df["dVang"].abs() * df["Vmag"]


df = df.drop(columns=["type"])
df.to_csv("data/grid_features.csv", index=False)

print(" Feature dataset created → grid_features.csv")
