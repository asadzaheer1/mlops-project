# MLOps Pipeline for Image Classification

End-to-end MLOps project: a Fashion-MNIST image classifier trained with experiment tracking, containerized, deployed on local Kubernetes, monitored with Prometheus + Grafana, and built via GitHub Actions CI/CD.

## Architecture

```
[Training] --MLflow--> [mlruns/] 
     |
     v
[models/model.pt]
     |
     v
[FastAPI app] --Dockerized--> [classifier:latest]
     |                              |
     v                              v
[/predict] [/metrics]        [kind Kubernetes cluster]
                                    |
                        +-----------+-----------+
                        v                       v
                  [Prometheus]              [Grafana]
                        ^                       |
                        +-------- scrapes ------+
```

## Prerequisites (Windows)

```powershell
choco install -y python git kubernetes-cli kubernetes-helm kind docker-desktop
```

Then make sure Docker Desktop is running.

## Step 1: Train the model (with MLflow tracking)

```powershell
cd mlops-project
python -m venv venv
.\venv\Scripts\activate
pip install -r training/requirements.txt
python training/train.py
```

This runs two experiments (lr=1e-3 and lr=1e-4) and logs to `./mlruns`.

View the MLflow UI:
```powershell
mlflow ui --backend-store-uri file:./mlruns
```
Open http://localhost:5000 and **take a screenshot** for your paper.

## Step 2: Build the Docker image

```powershell
docker build -t classifier:latest .
```

Test it locally:
```powershell
docker run -p 8000:8000 classifier:latest
```
Visit http://localhost:8000/docs. **Screenshot this** too.

## Step 3: Deploy to local Kubernetes

```powershell
kind create cluster --name mlops
kind load docker-image classifier:latest --name mlops
kubectl apply -f k8s/deployment.yaml
kubectl get pods -w
```

Once the pod is `Running`, port-forward:
```powershell
kubectl port-forward svc/classifier 8000:8000
```

Test: http://localhost:8000/docs. Hit `/predict` with any image.

## Step 4: Install Prometheus + Grafana (kube-prometheus-stack)

```powershell
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update
helm install prometheus prometheus-community/kube-prometheus-stack --set grafana.adminPassword=admin
kubectl apply -f k8s/servicemonitor.yaml
```

Wait for pods: `kubectl get pods`

Port-forward Grafana:
```powershell
kubectl port-forward svc/prometheus-grafana 3000:80
```
Log in at http://localhost:3000 with `admin / admin`.

Import **dashboard ID 14282** (FastAPI Observability). This gives you request rate, latency, and error metrics out of the box.

## Step 5: Run the load test

```powershell
pip install requests pillow numpy
python load_test.py http://localhost:8000 500
```

Record the numbers in a table. Then scale up:
```powershell
kubectl scale deployment classifier --replicas=3
python load_test.py http://localhost:8000 500
```
Record again. This is your cost-performance tradeoff experiment.

## Step 6: Push to GitHub

```powershell
git init
git add .
git commit -m "Initial MLOps pipeline"
git branch -M main
git remote add origin https://github.com/<your-username>/mlops-project.git
git push -u origin main
```

GitHub Actions will auto-run. Watch the green checkmark in the Actions tab and **screenshot it**.

## Project Structure

```
mlops-project/
├── app/                    # FastAPI serving code
│   ├── main.py
│   └── requirements.txt
├── training/               # Model training + MLflow
│   ├── train.py
│   └── requirements.txt
├── k8s/                    # Kubernetes manifests
│   ├── deployment.yaml
│   └── servicemonitor.yaml
├── .github/workflows/      # CI/CD
│   └── cicd.yml
├── paper/                  # IEEE research paper
│   └── paper.tex
├── Dockerfile
├── load_test.py
└── README.md
```
