# Lightweight image for the Fashion-MNIST classifier
FROM python:3.11-slim

WORKDIR /app

# Install system deps (needed by pillow / torch)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps (CPU torch to keep image small)
COPY app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.2.0 torchvision==0.17.0 && \
    pip install --no-cache-dir -r /app/requirements.txt

# Copy application + trained model
COPY app /app/app
COPY models /app/models

ENV MODEL_PATH=/app/models/model.pt
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
