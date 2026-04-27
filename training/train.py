"""
Train a tiny CNN on Fashion-MNIST and log to MLflow.
Runs two experiments with different learning rates to demonstrate tracking.
"""
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import mlflow
import mlflow.pytorch

# ----- Config -----
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
EPOCHS = 3  # keep tiny for speed
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


# ----- Model -----
class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.net(x)


def get_loaders():
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train = datasets.FashionMNIST(root="./data", train=True, download=True, transform=tfm)
    test = datasets.FashionMNIST(root="./data", train=False, download=True, transform=tfm)
    return DataLoader(train, batch_size=BATCH_SIZE, shuffle=True), DataLoader(test, batch_size=BATCH_SIZE)


def evaluate(model, loader):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss_sum += criterion(out, y).item()
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total, loss_sum / total


def run_experiment(lr: float, run_name: str):
    print(f"\n=== Running experiment: {run_name} (lr={lr}) ===")
    train_loader, test_loader = get_loaders()
    model = TinyCNN().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "lr": lr,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "optimizer": "Adam",
            "model": "TinyCNN",
        })

        start = time.time()
        for epoch in range(EPOCHS):
            model.train()
            for x, y in train_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
            acc, val_loss = evaluate(model, test_loader)
            mlflow.log_metrics({"val_acc": acc, "val_loss": val_loss}, step=epoch)
            print(f"  epoch {epoch+1}/{EPOCHS}  acc={acc:.4f}  loss={val_loss:.4f}")

        train_time = time.time() - start
        final_acc, _ = evaluate(model, test_loader)
        n_params = sum(p.numel() for p in model.parameters())

        mlflow.log_metrics({
            "train_time_sec": train_time,
            "final_acc": final_acc,
            "num_params": n_params,
        })

        # save model both to mlflow and to disk (disk copy is for the API)
        mlflow.pytorch.log_model(model, "model")
        model_path = os.path.join(MODEL_DIR, f"{run_name}.pt")
        torch.save(model.state_dict(), model_path)
        print(f"  saved -> {model_path}  (acc={final_acc:.4f}, time={train_time:.1f}s)")

        return final_acc, model_path


if __name__ == "__main__":
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("fashion-mnist-cnn")

    results = []
    for lr, name in [(1e-3, "run_lr_1e-3"), (1e-4, "run_lr_1e-4")]:
        acc, path = run_experiment(lr, name)
        results.append((name, lr, acc, path))

    # Pick best and copy as model.pt for serving
    best = max(results, key=lambda r: r[2])
    import shutil
    shutil.copy(best[3], os.path.join(MODEL_DIR, "model.pt"))
    print(f"\nBest run: {best[0]} (acc={best[2]:.4f}) -> models/model.pt")
