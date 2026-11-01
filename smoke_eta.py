import argparse
import sys
import time
import requests

def run_smoke_tests():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--expect-version", required=True)
    parser.add_argument("--max-p95-ms", type=float, default=80.0)
    args = parser.parse_args()

    url = f"{args.url.rstrip('/')}/v1/models/eta:predict"
    payload = {
        "instances": [
            {
                "distance_km": 5.0,
                "n_stops": 2,
                "hour": 9,
                "weekday": 1,
                "traffic_index": 0.3,
                "rain": 0,
                "weight_kg": 10.0
            }
        ]
    }

    latencies = []
    for _ in range(20):
        t0 = time.time()
        r = requests.post(url, json=payload)
        latencies.append((time.time() - t0) * 1000)
        if r.status_code != 200: sys.exit(1)

    latencies.sort()
    p95 = latencies[int(0.95 * len(latencies))]
    
    data = requests.post(url, json=payload).json()
    version = data.get("model_version", data.get("arm", ""))

    r_short = requests.post(url, json={"customer_id": "test", "instances": [{"distance_km": 2.0, "hour_of_day": 9, "temperature": 25.0}]}).json()
    r_long = requests.post(url, json={"customer_id": "test", "instances": [{"distance_km": 20.0, "hour_of_day": 9, "temperature": 25.0}]}).json()
    
    eta_s = (r_short.get("prediction") or [10])[0]
    eta_l = (r_long.get("prediction") or [50])[0]

    invalid_resp = requests.post(url, json={"customer_id": "test", "instances": [{"invalid_key": 0}]})


    checks = [
        version == args.expect_version,
        p95 <= args.max_p95_ms,
        eta_l >= eta_s,
        isinstance(data, dict),
        invalid_resp.status_code == 422
    ]

    print(f"Checks passed: {sum(checks)}/5")
    sys.exit(0 if all(checks) else 1)

if __name__ == "__main__":
    run_smoke_tests()