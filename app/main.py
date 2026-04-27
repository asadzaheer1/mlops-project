"""
FastAPI serving app for the Fashion-MNIST classifier.
Exposes /predict (POST) and /metrics (Prometheus).
"""
import io
import os
import torch
import torch.nn as nn
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from PIL import Image
from torchvision import transforms
from prometheus_fastapi_instrumentator import Instrumentator

MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.pt")
CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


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


# Load model at startup
device = torch.device("cpu")
model = TinyCNN().to(device)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"Loaded model from {MODEL_PATH}")
else:
    print(f"WARNING: no model found at {MODEL_PATH}, serving untrained model")

preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

app = FastAPI(title="Fashion-MNIST Classifier", version="1.0.0")


class PredictionResponse(BaseModel):
    predicted_class: str
    class_index: int
    confidence: float


@app.get("/")
def root():
    return {"status": "ok", "service": "fashion-mnist-classifier"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    try:
        img_bytes = await file.read()
        img = Image.open(io.BytesIO(img_bytes))
        tensor = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)
            conf, idx = torch.max(probs, dim=1)
        return PredictionResponse(
            predicted_class=CLASSES[idx.item()],
            class_index=int(idx.item()),
            confidence=float(conf.item()),
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")


# Prometheus metrics on /metrics
Instrumentator().instrument(app).expose(app)
