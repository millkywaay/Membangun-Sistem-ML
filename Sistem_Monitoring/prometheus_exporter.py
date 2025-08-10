import time
import psutil
from prometheus_client import start_http_server, Gauge, Counter
import requests
import json
import random
import logging
from flask import Flask, request
import threading

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logging.info("--- Memulai Prometheus Exporter ---")

REQUEST_COUNT = Counter('http_requests_total', 'Total number of prediction requests')
REQUEST_LATENCY = Gauge('http_request_latency_seconds', 'Prediction request latency')
CPU_USAGE = Gauge('system_cpu_usage_percent', 'Current CPU usage of the system')
RAM_USAGE = Gauge('system_ram_usage_percent', 'Current RAM usage of the system')
PREDICTION_FAILURES = Counter('prediction_failures_total', 'Total number of failed predictions')

app = Flask(__name__)

@app.route('/metrics_update', methods=['POST'])
def metrics_update():
    data = request.json
    if data.get("status") == "success":
        REQUEST_COUNT.inc()
        REQUEST_LATENCY.set(data.get("latency", 0.0))
        logging.info(f"Received success update. Latency: {data.get('latency', 0.0):.4f}s")
    elif data.get("status") == "failure":
        PREDICTION_FAILURES.inc()
        logging.info("Received failure update.")
    return "ok", 200

def update_metrics_loop():
    while True:
        CPU_USAGE.set(psutil.cpu_percent(interval=1))
        RAM_USAGE.set(psutil.virtual_memory().percent)
        time.sleep(random.uniform(3, 7))

if __name__ == '__main__':
    start_http_server(8001)
    logging.info("Prometheus metrics server berjalan di http://localhost:8001")
    threading.Thread(target=lambda: app.run(host="0.0.0.0", port=8001)).start()
    update_metrics_loop()
