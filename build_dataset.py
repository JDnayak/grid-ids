import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

normal = pd.read_csv("data/normal_labeled.csv")
attack = pd.read_csv("data/attack_features.csv")

data = pd.concat([normal, attack], ignore_index=True)
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

X = data.drop(columns=["label","time","bus"])
y = data["label"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

pd.to_pickle((X_train, X_test, y_train, y_test), "data/train_test.pkl")
pd.to_pickle(scaler, "data/scaler.pkl")

print("Train:", X_train.shape, "Test:", X_test.shape)
