import time
import requests
import numpy as np
import pandas as pd
from eta_data import FEATURES

def run_shadow():
    df = pd.read_csv("data/eta_fresh.csv").head(200)
    
    diffs = []
    prod_latencies = []
    cand_latencies = []
    differ_count = 0

    url_prod = "http://127.0.0.1:5101/invocations"
    url_cand = "http://127.0.0.1:5102/invocations"
    headers = {"Content-Type": "application/json"}

    for _, row in df.iterrows():
        payload = {"dataframe_records": [row[FEATURES].to_dict()]}

        start = time.time()
        resp_p = requests.post(url_prod, json=payload, headers=headers)
        prod_latencies.append((time.time() - start) * 1000)
        
        start = time.time()
        resp_c = requests.post(url_cand, json=payload, headers=headers)
        cand_latencies.append((time.time() - start) * 1000)

        res_p = resp_p.json()
        res_c = resp_c.json()

        pred_p = res_p[0] if isinstance(res_p, list) else res_p.get("predictions", res_p)[0]
        if isinstance(pred_p, dict):
            pred_p = pred_p.get("eta_minutes", list(pred_p.values())[0])

        pred_c = res_c[0] if isinstance(res_c, list) else res_c.get("predictions", res_c)[0]
        if isinstance(pred_c, dict):
            pred_c = pred_c.get("eta_minutes", list(pred_c.values())[0])

        diff = abs(pred_p - pred_c)
        diffs.append(diff)

        if diff > 10.0:
            differ_count += 1

    mean_abs_diff = np.mean(diffs)
    pct_differ = (differ_count / len(df)) * 100
    prod_p95 = np.percentile(prod_latencies, 95)
    cand_p95 = np.percentile(cand_latencies, 95)

    print(f"Mean Absolute Difference: {mean_abs_diff:.2f} mins")
    print(f"Percentage differing > 10 mins: {pct_differ:.2f}%")
    print(f"Prod p95 Latency: {prod_p95:.2f} ms")
    print(f"Candidate p95 Latency: {cand_p95:.2f} ms")

if __name__ == "__main__":
    run_shadow()
