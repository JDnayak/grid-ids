import pandas as pd
import numpy as np

attack = pd.read_csv("data/attack_grid_timeseries.csv")

attack = attack.sort_values(["bus", "time"]).reset_index(drop=True)

# First-order differences per bus
for col in ["Vmag", "Vang", "P", "Q"]:
    attack[f"d{col}"] = attack.groupby("bus")[col].diff().fillna(0)

# Voltage deviation from 1 pu
attack["Vdev"] = attack["Vmag"] - 1.0
attack["absVdev"] = attack["Vdev"].abs()

# Spatial voltage gradient (bus-wise difference)
attack["spatial_dV"] = attack.groupby("time")["Vmag"].transform(
    lambda x: x - x.mean()
)

# Power residual
attack["power_residual"] = np.sqrt(attack["P"]**2 + attack["Q"]**2)

# Angular energy proxy
attack["ang_energy"] = 0.5 * attack["Vang"]**2

# Keep exact same columns as normal features
cols = [
    "time","bus","Vmag","Vang","P","Q",
    "dVmag","dVang","dP","dQ",
    "Vdev","absVdev","spatial_dV",
    "power_residual","ang_energy"
]

attack_feat = attack[cols]
attack_feat["label"] = 1

attack_feat.to_csv("data/attack_features.csv", index=False)

print("Saved attack_features.csv", attack_feat.shape)
