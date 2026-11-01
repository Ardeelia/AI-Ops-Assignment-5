import time
import pandas as pd
import requests
import ray
from ray import serve
from eta_ray import build

def run_verification():
    try:
        serve.shutdown()
    except Exception:
        pass
    try:
        ray.shutdown()
    except Exception:
        pass

    time.sleep(2)

    ray.init(num_cpus=2, ignore_reinit_error=True)
    serve.start(http_options={"host": "127.0.0.1", "port": 8005})

    try:
        df_sample = pd.read_csv("data/eta_fresh.csv").head(1).to_dict(orient="records")
    except Exception:
        df_sample = [{
            "distance_km": 5.0,
            "n_stops": 2,
            "hour": 9,
            "weekday": 1,
            "traffic_index": 0.3,
            "rain": 0,
            "weight_kg": 10.0
        }]

    url = "http://127.0.0.1:8005/v1/models/eta:predict"

    print("Deploying app with weight = 0.2...")
    serve.run(build(weight=0.2), name="eta_app")
    time.sleep(4)

    customer_ids = [f"cust_{i}" for i in range(1000)]
    initial_arms = {}

    v2_count = 0
    for cid in customer_ids:
        resp = requests.post(url, json={"customer_id": cid, "instances": df_sample})
        arm = resp.json()["arm"]
        initial_arms[cid] = arm
        if arm == "v2":
            v2_count += 1

    share_v2 = v2_count / 1000.0
    print(f"(a) Candidate share with weight 0.2: {share_v2:.3f}")
    assert abs(share_v2 - 0.2) <= 0.04, f"Share {share_v2} not within +/- 0.04 of 0.2"

    subset_200 = customer_ids[:200]
    for cid in subset_200:
        resp = requests.post(url, json={"customer_id": cid, "instances": df_sample})
        arm = resp.json()["arm"]
        assert arm == initial_arms[cid], f"Sticky routing failed for {cid}"
    print("(b) Verified: 200 customers got the same arm on a second call.")

    print("Redeploying identical app...")
    serve.run(build(weight=0.2), name="eta_app")
    time.sleep(3)

    for cid in subset_200:
        resp = requests.post(url, json={"customer_id": cid, "instances": df_sample})
        arm = resp.json()["arm"]
        assert arm == initial_arms[cid], f"Redeploy consistency failed for {cid}"
    print("(c) Verified: Stickiness holds after redeploying identical app.")

    v2_customers = [cid for cid, arm in initial_arms.items() if arm == "v2"]
    print("Raising weight to 0.5...")
    serve.run(build(weight=0.5), name="eta_app")
    time.sleep(3)

    for cid in v2_customers:
        resp = requests.post(url, json={"customer_id": cid, "instances": df_sample})
        arm = resp.json()["arm"]
        assert arm == "v2", f"Monotonicity violated: customer {cid} moved from v2 to v1"
    print(f"(d) Verified: All {len(v2_customers)} candidate customers remained on v2 after weight raised to 0.5.")

    v1_customers = [cid for cid, arm in initial_arms.items() if arm == "v1"][:50]
    headers = {"X-Beta": "1"}
    for cid in v1_customers:
        resp = requests.post(url, json={"customer_id": cid, "instances": df_sample}, headers=headers)
        arm = resp.json()["arm"]
        assert arm == "v2", f"Header override failed for {cid}"
    print("(e) Verified: Header override X-Beta: 1 successfully forced candidate for 50 requests.")

    print("\nAll verification checks passed successfully!")

if __name__ == "__main__":
    try:
        run_verification()
    finally:
        serve.shutdown()
        ray.shutdown()