import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from transformers import pipeline
from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("hf-inference-api")

MODEL_NAME = os.getenv("MODEL_NAME", "distilbert-base-uncased-finetuned-sst-2-english")


@asynccontextmanager
async def lifespan(app: FastAPI):
    start = time.perf_counter()
    logger.info("Loading Hugging Face model: %s", MODEL_NAME)
    classifier = pipeline("sentiment-analysis", model=MODEL_NAME)
    app.state.classifier = classifier
    app.state.model_name = MODEL_NAME
    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
    logger.info("Model loaded in %.1f ms", elapsed_ms)
    try:
        yield
    finally:
        app.state.classifier = None
        logger.info("Shutting down inference service")


app = FastAPI(title="HF Inference Microservice", version="1.1.0", lifespan=lifespan)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/health", response_model=HealthResponse)
async def health(request: Request):
    loaded = getattr(request.app.state, "classifier", None) is not None
    return HealthResponse(
        status="ok" if loaded else "starting",
        model_loaded=loaded,
        model=getattr(request.app.state, "model_name", MODEL_NAME),
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(payload: PredictRequest, request: Request):
    classifier = getattr(request.app.state, "classifier", None)
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model not ready")

    start = time.perf_counter()
    try:
        raw = classifier(payload.text, truncation=True)[0]
    except Exception as exc:
        logger.exception("Inference failed [req=%s]", request.state.request_id)
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        "POST /predict [req=%s] label=%s score=%.4f latency_ms=%.2f",
        request.state.request_id,
        raw["label"],
        raw["score"],
        latency_ms,
    )
    return PredictResponse(
        label=raw["label"],
        score=round(float(raw["score"]), 4),
        model=request.app.state.model_name,
        latency_ms=latency_ms,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(payload: BatchPredictRequest, request: Request):
    classifier = getattr(request.app.state, "classifier", None)
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model not ready")

    if any(not t.strip() for t in payload.texts):
        raise HTTPException(status_code=422, detail="Texts must not be blank")

    start = time.perf_counter()
    try:
        raw_list = classifier(payload.texts, truncation=True, batch_size=8)
    except Exception as exc:
        logger.exception("Batch inference failed [req=%s]", request.state.request_id)
        raise HTTPException(status_code=500, detail=f"Batch inference failed: {exc}") from exc

    total_ms = round((time.perf_counter() - start) * 1000, 2)
    per_item_ms = round(total_ms / len(raw_list), 2)
    items = [
        PredictResponse(
            label=item["label"],
            score=round(float(item["score"]), 4),
            model=request.app.state.model_name,
            latency_ms=per_item_ms,
        )
        for item in raw_list
    ]
    return BatchPredictResponse(results=items, total_latency_ms=total_ms)