import pandas as pd
import numpy as np



df = pd.read_csv("data/grid_measurements.csv")



ATTACK_START = 40
ATTACK_END   = 60
TARGET_BUSES = [1, 2]     # coordinated multi-bus attack
V_SCALE      = 1.08       # 8% false voltage
ANGLE_SHIFT  = 0.10       # rad
P_SCALE      = 1.10


attack_mask = (
    (df["time"] >= ATTACK_START) &
    (df["time"] <= ATTACK_END) &
    (df["bus"].isin(TARGET_BUSES))
)

df_attack = df.copy()

df_attack.loc[attack_mask, "Vmag"] *= V_SCALE
df_attack.loc[attack_mask, "Vang"] += ANGLE_SHIFT
df_attack.loc[attack_mask, "P"]    *= P_SCALE



df_attack.to_csv("data/attack_grid_timeseries.csv", index=False)

print(" Attack injected → attack_grid_timeseries.csv created")
