import time
import numpy as np
import pandas as pd
import mlflow
import mlflow.pyfunc
from eta_data import make_data, FEATURES

def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    promotion = True
    
    mae_improved = round((prod['mae'] - cand['mae']) / prod['mae'], 6)
    rush_hour_improve = round(cand['mae_rush'] - prod['mae_rush'], 6)
    rush_slice_improve = round(cand['mae_rain'] - prod['mae_rain'], 6)
    
    if(mae_improved < min_rel_gain):
        promotion_crit_1 = False 
        promotion = False
    else:
        promotion_crit_1 = True
    
    if(cand['p95_ms'] > max_p95_ms):
        promotion_crit_2 = False 
        promotion = False
    else:
        promotion_crit_2 = True

    if(rush_hour_improve > max_slice_regression):
        promotion_crit_3 = False 
        promotion = False
    else:
        promotion_crit_3 = True 

    if(rush_slice_improve > max_slice_regression):
        promotion_crit_4 = False 
        promotion = False
    else:
        promotion_crit_4 = True 

    criteria_results = {
        "mae_improvement": promotion_crit_1,
        "latency_ok": promotion_crit_2,
        "rush_slice_ok": promotion_crit_3,
        "rain_slice_ok": promotion_crit_4
    }

    return {
        "criteria": criteria_results,
        "promote": promotion
    }

def promotion_gate(**thresholds):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = mlflow.tracking.MlflowClient()

    prod_model =mlflow.pyfunc.load_model("models:/eta-model@prod")
    cand_model = mlflow.pyfunc.load_model("models:/eta-model@candidate")

    df = make_data(2000, seed=99)
    X = df[FEATURES]
    
    rush_mask = ((df["hour"] >= 7) & (df["hour"] <= 9)) | ((df["hour"] >= 16) & (df["hour"] <= 19))
    rain_mask = (df["rain"] == 1)

    def evaluate_model(model_wrapper, model_name):
        preds = model_wrapper.predict(X)["eta_minutes"]
        actuals = df["eta_minutes"]

        overall_mae = np.mean(np.abs(preds - actuals))
        rush_mae = np.mean(np.abs(preds[rush_mask] - actuals[rush_mask]))
        rain_mae = np.mean(np.abs(preds[rain_mask] - actuals[rain_mask]))

        latencies = []
        single_row = X.iloc[[0]]
        for _ in range(200):
            start = time.time()
            model_wrapper.predict(single_row)
            latencies.append((time.time() - start) * 1000)
        
        p95 = np.percentile(latencies, 95)

        return {
            "mae": overall_mae,
            "mae_rush": rush_mae,
            "mae_rain": rain_mae,
            "p95_ms": p95
        }

    prod_metrics = evaluate_model(prod_model, "prod")
    cand_metrics = evaluate_model(cand_model, "candidate")

    result = decide(prod_metrics, cand_metrics, **thresholds)
    
    print("--- Promotion Gate Results ---")
    print("Prod Metrics:", prod_metrics)
    print("Cand Metrics:", cand_metrics)
    print("Decision Output:", result)
    return result

if __name__ == "__main__":
    print("Running Promotion Gate with Default Thresholds:")
    promotion_gate()
    
    print("\nRunning Promotion Gate with min_rel_gain=0.60:")
    promotion_gate(min_rel_gain=0.60)