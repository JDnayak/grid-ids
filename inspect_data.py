import pandas as pd

normal_raw = pd.read_csv("data/grid_measurements.csv")
normal_feat = pd.read_csv("data/grid_features.csv")
attack_raw = pd.read_csv("data/attack_grid_timeseries.csv")

print("Normal RAW:", normal_raw.shape)
print("Normal FEAT:", normal_feat.shape)
print("Attack RAW:", attack_raw.shape)

print("\nNormal feature columns:")
print(normal_feat.columns)

print("\nAttack raw columns:")
print(attack_raw.columns)

print("\nMissing values (normal_feat):")
print(normal_feat.isnull().sum())

print("\nMissing values (attack_raw):")
print(attack_raw.isnull().sum())
