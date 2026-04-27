"""
Simple load test: send N requests and measure latency.
Usage: python load_test.py http://localhost:30080 100
"""
import sys
import time
import statistics
import io
import requests
from PIL import Image
import numpy as np


def make_dummy_image():
    """Create a 28x28 grayscale image in memory."""
    arr = (np.random.rand(28, 28) * 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def run_load_test(url: str, n: int = 100):
    latencies = []
    errors = 0
    print(f"Sending {n} requests to {url}/predict ...")
    total_start = time.time()

    for i in range(n):
        img = make_dummy_image()
        start = time.time()
        try:
            r = requests.post(f"{url}/predict", files={"file": ("img.png", img, "image/png")}, timeout=10)
            latency = (time.time() - start) * 1000  # ms
            if r.status_code == 200:
                latencies.append(latency)
            else:
                errors += 1
        except Exception as e:
            errors += 1
            print(f"  request {i} error: {e}")

        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{n} done")

    total_time = time.time() - total_start

    if latencies:
        print("\n=== Results ===")
        print(f"Requests:    {n}")
        print(f"Successful:  {len(latencies)}")
        print(f"Errors:      {errors}")
        print(f"Total time:  {total_time:.2f} s")
        print(f"Throughput:  {len(latencies)/total_time:.2f} req/s")
        print(f"Latency ms -> mean={statistics.mean(latencies):.2f} "
              f"median={statistics.median(latencies):.2f} "
              f"p95={sorted(latencies)[int(len(latencies)*0.95)-1]:.2f} "
              f"min={min(latencies):.2f} max={max(latencies):.2f}")
    else:
        print("All requests failed!")


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:30080"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    run_load_test(url.rstrip("/"), n)
