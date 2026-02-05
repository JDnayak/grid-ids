import torch
import pandas as pd
from model import GridIDS

X_train, X_test, y_train, y_test = pd.read_pickle("data/train_test.pkl")

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)

model = GridIDS(X_train.shape[1])
criterion = torch.nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(50):
    preds = model(X_train)
    loss = criterion(preds, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# Test accuracy
with torch.no_grad():
    test_preds = (model(X_test) > 0.5).float()
    acc = (test_preds == y_test).float().mean()
    print("Test Accuracy:", acc.item())
    
torch.save(model.state_dict(), "data/grid_ids.pt")
print("Model saved → data/grid_ids.pt")
