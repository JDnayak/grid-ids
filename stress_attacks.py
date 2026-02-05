import pandas as pd
import numpy as np

normal = pd.read_csv("data/grid_measurements.csv")

# ---- Stealth bias attack ----
stealth = normal.copy()
stealth["Vmag"] += 0.02   # small but consistent drift
stealth["P"] *= 1.05
stealth["type"] = "stealth"

# ---- Replay attack ----
replay = normal.copy()
replay["Vmag"] = replay["Vmag"].sample(frac=1).values
replay["type"] = "replay"

# ---- Coordinated spatial attack ----
coord = normal.copy()
for t in coord["time"].unique():
    mask = coord["time"] == t
    coord.loc[mask, "Vmag"] += np.linspace(-0.05, 0.05, mask.sum())
coord["type"] = "coordinated"

stress = pd.concat([stealth, replay, coord])
stress.to_csv("data/stress_raw.csv", index=False)

print("Stress attacks generated:", stress.shape)
