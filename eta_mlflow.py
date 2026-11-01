import os
import time
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.pyfunc
from mlflow.models import infer_signature
from eta_data import make_data, FEATURES

class ETAPyFuncWrapper(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.bundle = joblib.load(context.artifacts["model_bundle"])
        self.model = self.bundle["model"]
        self.version = self.bundle["version"]
        self.feature_columns = self.bundle["feature_columns"]

    def predict(self, context, model_input):
        df = pd.DataFrame(model_input)[self.feature_columns]
        preds = self.model.predict(df)

        result = pd.DataFrame({
            "eta_minutes": pd.Series(preds).round(1),
            "model_version": self.version
        })
        return result

def register():
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("eta-mlflow-experiment")
    
    client = mlflow.tracking.MlflowClient()
    model_name = "eta-model"

    try:
        client.create_registered_model(model_name)
    except Exception:
        pass 

    versions_to_log = [
        ("v1", "data/eta_v1.joblib"),
        ("v2", "data/eta_v2.joblib")
    ]

    train_df = pd.read_csv("data/eta_train.csv")[FEATURES].head(5)
    registered_versions = {}

    for v, path in versions_to_log:
        if not os.path.exists(path):
            print(f"Error: {path} not found. Please run eta_data.py first.")
            return

        with mlflow.start_run(run_name=f"log_{v}") as run:
            python_model = ETAPyFuncWrapper()

            bundle = joblib.load(path)
            sample_preds = bundle["model"].predict(train_df)
            sample_output = pd.DataFrame({
                "eta_minutes": pd.Series(sample_preds).round(1),
                "model_version": v
            })
            
            signature = infer_signature(train_df, sample_output)
            artifacts = {"model_bundle": path}
            pip_reqs = ["mlflow", "scikit-learn", "pandas", "joblib", "numpy"]

            model_info = mlflow.pyfunc.log_model(
                artifact_path=f"eta_{v}_model",
                python_model=python_model,
                artifacts=artifacts,
                signature=signature,
                input_example=train_df,
                pip_requirements=pip_reqs
            )

            mv = mlflow.register_model(
                model_uri=model_info.model_uri,
                name=model_name
            )
            registered_versions[v] = mv.version
            print(f"Successfully logged and registered version {v} as model version {mv.version}")

    if "v1" in registered_versions:
        client.set_registered_model_alias(model_name, "prod", registered_versions["v1"])
        print(f"Assigned alias 'prod' to version {registered_versions['v1']}")
    
    if "v2" in registered_versions:
        client.set_registered_model_alias(model_name, "candidate", registered_versions["v2"])
        print(f"Assigned alias 'candidate' to version {registered_versions['v2']}")

def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    promotion = True
    
    mae_improved = round((prod['mae'] - cand['mae']) / prod['mae'], 6)
    rush_hour_improve = round(cand['mae_rush'] - prod['mae_rush'], 6)
    rush_slice_improve = round(cand['mae_rain'] - prod['mae_rain'], 6)
    
    if mae_improved < min_rel_gain:
        promotion_crit_1 = False 
        promotion = False
    else:
        promotion_crit_1 = True
    
    if cand['p95_ms'] > max_p95_ms:
        promotion_crit_2 = False 
        promotion = False
    else:
        promotion_crit_2 = True

    if rush_hour_improve > max_slice_regression:
        promotion_crit_3 = False 
        promotion = False
    else:
        promotion_crit_3 = True 

    if rush_slice_improve > max_slice_regression:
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
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)

    prod_model = mlflow.pyfunc.load_model("models:/eta-model@prod")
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
    print("Running registration...")
    register()
    
    print("\nRunning Promotion Gate with Default Thresholds:")
    promotion_gate()