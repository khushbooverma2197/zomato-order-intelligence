"""FastAPI service: ETA, cancellation risk and the support assistant behind input/output guardrails.

Run: PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import json
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

from app.assistant import REFUSAL, answer, config
from guardrails.input_guard import check_input
from guardrails.output_guard import guard_output
from mlops.monitoring import MONITOR, Timer, log_prediction
from src.common import MODELS, sha256_file
from src.features import CATEGORICAL_FEATURES, INPUT_COLUMNS, NUMERIC_FEATURES

STATE: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STATE["eta"] = joblib.load(MODELS / "eta_pipeline.joblib")
    STATE["cancel"] = joblib.load(MODELS / "cancel_pipeline.joblib")
    STATE["threshold_info"] = json.loads((MODELS / "cancel_threshold.json").read_text())
    STATE["eta_version"] = "eta-" + sha256_file(MODELS / "eta_pipeline.joblib")[:12]
    STATE["cancel_version"] = "cancel-" + sha256_file(MODELS / "cancel_pipeline.joblib")[:12]
    eta_metrics = MODELS / "eta_metrics.json"
    STATE["eta_rmse"] = json.loads(eta_metrics.read_text())["test_rmse"] if eta_metrics.exists() else None
    yield
    STATE.clear()


app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0", lifespan=lifespan)


class OrderRequest(BaseModel):
    restaurant_id: int = Field(ge=1, le=240)
    order_ts: datetime
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0, le=50)
    rider_load: int = Field(ge=0, le=20)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def _frame(req: OrderRequest) -> pd.DataFrame:
    row = req.model_dump()
    row["order_ts"] = req.order_ts.strftime("%Y-%m-%d %H:%M:%S")
    return pd.DataFrame([row])[INPUT_COLUMNS]


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API. See /docs, /health and /info."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "eta_model": {"name": type(STATE["eta"].named_steps["model"]).__name__, "version": STATE["eta_version"]},
        "cancel_model": {"name": type(STATE["cancel"].named_steps["model"]).__name__, "version": STATE["cancel_version"],
                         "threshold": STATE["threshold_info"]["threshold"]},
        "request_fields": INPUT_COLUMNS,
        "model_features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES},
        "excluded_inputs": ["prep_time_min (not known when the estimate is shown)"],
        "assistant": config(),
        "monitoring": MONITOR.snapshot(),
    }


@app.post("/predict/eta")
def predict_eta(req: OrderRequest):
    with Timer() as t:
        eta = float(STATE["eta"].predict(_frame(req))[0])
    MONITOR.record("/predict/eta", t.ms)
    log_prediction("/predict/eta", STATE["eta_version"], round(eta, 3), STATE["eta_rmse"], t.ms)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(req: OrderRequest):
    thr = STATE["threshold_info"]["threshold"]
    with Timer() as t:
        p = float(STATE["cancel"].predict_proba(_frame(req))[0, 1])
        flag = int(p >= thr)
    MONITOR.record("/predict/cancel-risk", t.ms, flag=flag)
    log_prediction("/predict/cancel-risk", STATE["cancel_version"], flag, round(max(p, 1 - p), 4), t.ms)
    return {"cancel_probability": p, "flag": flag, "threshold": thr, "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support_ask(req: AskRequest):
    with Timer() as t:
        guard_in = check_input(req.question)
        decisions = {"input": {k: guard_in[k] for k in ("level1_keyword", "level2_classifier", "injection", "harm_category", "harm_action")}}
        if guard_in["injection"]:
            result = {"answer": REFUSAL, "refused": True, "sources": []}
            decisions["threshold"] = "skipped"
        elif guard_in["harm_action"] != "allow":
            result = {"answer": guard_in["harm_message"], "refused": True, "sources": []}
            decisions["threshold"] = "skipped"
        else:
            try:
                a = answer(req.question)
            except Exception as exc:  # store or models missing (e.g. inside a fresh container)
                a = {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": None, "threshold": None, "error": type(exc).__name__}
            result = {"answer": a["answer"], "refused": a["refused"], "sources": a["sources"]}
            decisions["threshold"] = {"top_similarity": a.get("top_similarity"), "threshold": a.get("threshold"),
                                      "outcome": "refused" if a["refused"] else "answered"}
        out = guard_output(result["answer"])
        result["answer"] = out["text"]
        decisions["output"] = out["actions"]
    MONITOR.record("/support/ask", t.ms)
    log_prediction("/support/ask", "assistant-1", "refused" if result["refused"] else "answered", None, t.ms)
    return {**result, "guardrails": decisions}


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    MONITOR.record(request.url.path, 0.0, error=True)
    return await request_validation_exception_handler(request, exc)
