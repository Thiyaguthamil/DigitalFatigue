"""FastAPI server exposing the cohort analytics + ML pipelines."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .modeling import VALID_MODES, get_workspace, predict_single

VALID_DATASETS = ("data2", "data1")

app = FastAPI(title="Digital Fatigue Analytics API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    values: dict[str, float] = {}


def _validate(dataset_id: str, mode: str | None = None):
    if dataset_id not in VALID_DATASETS:
        raise HTTPException(status_code=404, detail=f"Unknown dataset: {dataset_id}")
    if mode is not None and mode not in VALID_MODES:
        raise HTTPException(status_code=404, detail=f"Unknown mode: {mode}")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/workspace/{dataset_id}")
def workspace(dataset_id: str):
    _validate(dataset_id)
    try:
        return get_workspace(dataset_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/predict/{dataset_id}/{mode}")
def predict(dataset_id: str, mode: str, payload: PredictRequest):
    _validate(dataset_id, mode)
    try:
        return predict_single(dataset_id, mode, payload.values)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
