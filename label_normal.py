import pandas as pd

normal = pd.read_csv("data/grid_features.csv")
normal["label"] = 0

normal.to_csv("data/normal_labeled.csv", index=False)
print("Saved normal_labeled.csv", normal.shape)
