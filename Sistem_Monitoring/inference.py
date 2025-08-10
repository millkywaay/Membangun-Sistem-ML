import requests
import json
import random
import time
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


MODEL_API_URL = "http://127.0.0.1:5002/invocations"
EXPORTER_API_URL = "http://127.0.0.1:8001/metrics_update"

def get_dummy_input():
    """Membuat data input dummy yang sesuai dengan 25 fitur."""
    return {
        "dataframe_split": {
            "columns": [
                "age", "trestbps", "chol", "thalch", "oldpeak", "ca",
                "sex_Female", "sex_Male", "cp_asymptomatic", "cp_atypical angina",
                "cp_non-anginal", "cp_typical angina", "fbs_False", "fbs_True",
                "restecg_lv hypertrophy", "restecg_normal", "restecg_st-t abnormality",
                "exang_False", "exang_True", "slope_downsloping", "slope_flat",
                "slope_upsloping", "thal_fixed defect", "thal_normal",
                "thal_reversable defect"
            ],
            "data": [[random.uniform(-2, 2) for _ in range(25)]]
        }
    }

if __name__ == '__main__':
    logging.info("--- Memulai script inference.py ---")
    logging.info(f"Target Model API: {MODEL_API_URL}")
    logging.info(f"Target Exporter API: {EXPORTER_API_URL}")

    try:
        logging.info("Mencoba koneksi awal ke server model...")
        requests.post(MODEL_API_URL, data=json.dumps(get_dummy_input()), headers={'Content-Type': 'application/json'}, timeout=5)
        logging.info("Koneksi awal ke server model berhasil.")
    except requests.exceptions.RequestException as e:
        logging.error(f"GAGAL terhubung ke server model: {e}")
        logging.error("Pastikan Terminal 1 (mlflow models serve) sedang berjalan dan tidak ada error.")
        exit()

    logging.info("Memasuki loop pengiriman request...")

    while True:
        try:
            logging.info("Mengirim request ke model...")
            start_time = time.time()
            response = requests.post(
                MODEL_API_URL,
                data=json.dumps(get_dummy_input()),
                headers={'Content-Type': 'application/json'},
                timeout=5
            )
            response.raise_for_status()
            latency = time.time() - start_time
            logging.info(f"Request ke model berhasil. Latency: {latency:.4f}s.")

            try:
                logging.info("Mengirim update 'success' ke exporter...")
                requests.post(EXPORTER_API_URL, json={'status': 'success', 'latency': latency}, timeout=2)
            except requests.exceptions.RequestException as e_exp:
                logging.warning(f"Gagal mengirim update ke exporter: {e_exp}")

        except requests.exceptions.RequestException as e:
            logging.error(f"Request ke model GAGAL: {e}")
            try:
                logging.info("Mengirim update 'failure' ke exporter...")
                requests.post(EXPORTER_API_URL, json={'status': 'failure'}, timeout=2)
            except requests.exceptions.RequestException as e_exp_fail:
                logging.warning(f"Gagal mengirim update 'failure' ke exporter: {e_exp_fail}")

        sleep_duration = random.uniform(3, 7)
        logging.info(f"Menunggu {sleep_duration:.2f} detik...")
        time.sleep(sleep_duration)