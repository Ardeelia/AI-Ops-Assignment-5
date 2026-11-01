import hashlib
import time
from fastapi import FastAPI, Header, Request
import mlflow
from ray import serve
import pandas as pd

app = FastAPI()

@serve.deployment(ray_actor_options={"num_cpus": 0.4})
class EtaModel:
    def __init__(self, model_uri: str, extra_work_ms: float = 0.0):
        self.model = mlflow.pyfunc.load_model(model_uri)
        self.extra_work_ms = extra_work_ms

    def predict(self, instances: list):
        if self.extra_work_ms > 0:
            time.sleep(self.extra_work_ms / 1000.0)
        
        df = pd.DataFrame(instances)
        preds = self.model.predict(df)
        
        if hasattr(preds, "tolist"):
            return preds.tolist()
        return list(preds)

@serve.deployment(ray_actor_options={"num_cpus": 0.4})
@serve.ingress(app)
class EtaRouter:
    def __init__(self, prod_deployment, cand_deployment, weight: float):
        self.prod = prod_deployment
        self.cand = cand_deployment
        self.weight = weight

    def _should_use_candidate(self, customer_id: str) -> bool:
        hash_val = int(hashlib.md5(customer_id.encode("utf-8")).hexdigest(), 16)
        return (hash_val % 10000) / 10000.0 < self.weight

    @app.post("/v1/models/eta:predict")
    async def predict(self, request: Request, x_beta: str = Header(None, alias="X-Beta")):
        body = await request.json()
        customer_id = body.get("customer_id", "")
        instances = body.get("instances", [])

        use_candidate = False
        if x_beta == "1":
            use_candidate = True
        else:
            use_candidate = self._should_use_candidate(customer_id)

        if use_candidate:
            preds = await self.cand.predict.remote(instances)
            arm = "v2"
        else:
            preds = await self.prod.predict.remote(instances)
            arm = "v1"

        return {
            "predictions": preds,
            "arm": arm
        }

def build(weight: float = 0.1, extra_work_ms: float = 0.0):
    prod = EtaModel.options(
        name="EtaModelProd",
        num_replicas=2,
        ray_actor_options={"num_cpus": 0.4}
    ).bind("models:/eta-model@prod", extra_work_ms)
    
    cand = EtaModel.options(
        name="EtaModelCand",
        autoscaling_config={"min_replicas": 1, "max_replicas": 3},
        ray_actor_options={"num_cpus": 0.4}
    ).bind("models:/eta-model@candidate", extra_work_ms)
    
    return EtaRouter.bind(prod, cand, weight)