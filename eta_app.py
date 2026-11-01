import os
import time
import uuid
import joblib
import pandas as pd
from typing import List
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, model_validator
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

class DeliveryInstance(BaseModel):
    distance_km: float = Field(..., ge=0.1, le=500)
    n_stops: int = Field(..., ge=1, le=60)
    hour: int = Field(..., ge=0, le=23)
    weekday: int = Field(..., ge=0, le=6)
    traffic_index: float = Field(..., ge=0.0, le=1.0)
    rain: int = Field(..., ge=0, le=1)
    weight_kg: float = Field(..., gt=0, le=1000)

    @model_validator(mode="after")
    def validate_cross_fields(self) -> "DeliveryInstance":
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("The requested route is infeasible.")
        return self

class ETARequest(BaseModel):
    instances: List[DeliveryInstance] = Field(..., min_length=1, max_length=500)

class ETAResponse(BaseModel):
    predictions: List[float]
    model_version: str
    request_id: str

app = FastAPI()

model_path = os.getenv("ETA_MODEL", "data/eta_v1.joblib")
bundle = joblib.load(model_path)
model = bundle["model"]
feature_columns = bundle["feature_columns"]
model_version = str(bundle["version"])

REQUESTS = Counter("eta_requests_total", "Total requests", ["path", "status"])
LATENCY = Histogram("eta_request_latency_seconds", "Request latency", ["path"])

@app.middleware("http")
async def request_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    request.state.request_id = request_id
    
    if request.url.path == "/metrics":
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    start_time = time.time()
    path = request.url.path
    status_code = 200

    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    except Exception:
        status_code = 500
        return JSONResponse(
            status_code=500,
            content={"error": "internal_error", "request_id": request_id},
            headers={"X-Request-ID": request_id}
        )
    finally:
        duration = time.time() - start_time
        REQUESTS.labels(path=path, status=str(status_code)).inc()
        LATENCY.labels(path=path).observe(duration)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    request_id = getattr(request.state, "request_id", None) or str(uuid.uuid4())
    details = [{"field": ".".join(str(x) for x in err.get("loc", []) if x != "body"), "msg": err.get("msg")} for err in exc.errors()]
    return JSONResponse(
        status_code=422,
        content={"error": "validation_failed", "details": details, "request_id": request_id},
        headers={"X-Request-ID": request_id}
    )

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", None) or str(uuid.uuid4())
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "request_id": request_id},
        headers={"X-Request-ID": request_id}
    )

@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": model_version}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.post("/v1/models/eta:predict", response_model=ETAResponse)
def predict_eta(payload: ETARequest, request: Request):
    instances_data = [instance.model_dump() for instance in payload.instances]
    df = pd.DataFrame(instances_data)[feature_columns]
    raw_predictions = model.predict(df)
    rounded_predictions = [round(float(p), 1) for p in raw_predictions]
    
    return ETAResponse(
        predictions=rounded_predictions,
        model_version=model_version,
        request_id=request.state.request_id
    )