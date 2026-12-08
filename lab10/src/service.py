import json
import os
from contextlib import asynccontextmanager
from hashlib import sha256
from time import perf_counter
from typing import Annotated

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .model import CLASS_COUNT, IMAGE_SHAPE, LAB, MODEL_PATH, FashionClassifier, preprocess
from .monitoring import REFERENCE_PATH, DriftMonitor, JsonlLog, timestamp

Pixel = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
Row = Annotated[list[Pixel], Field(min_length=IMAGE_SHAPE[1], max_length=IMAGE_SHAPE[1])]
Image = Annotated[list[Row], Field(min_length=IMAGE_SHAPE[0], max_length=IMAGE_SHAPE[0])]
Probabilities = Annotated[list[float], Field(min_length=CLASS_COUNT, max_length=CLASS_COUNT)]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pixels: Image


class PredictResponse(BaseModel):
    probabilities: Probabilities
    prediction: int
    confidence: float


def create_app(model_path=MODEL_PATH, log_dir=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.model = FashionClassifier(model_path)
        app.state.log = JsonlLog(log_dir or os.environ.get("LAB10_LOG_DIR", LAB / "logs"))
        reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
        app.state.monitor = DriftMonitor(reference["mean_pixel_intensity"], app.state.log)
        yield

    app = FastAPI(title="Fashion-MNIST Inference", version="1.0", lifespan=lifespan)

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        start = perf_counter()
        time = timestamp()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            app.state.log.write(
                "requests.jsonl",
                {
                    "time": time,
                    "method": request.method,
                    "path": request.url.path,
                    "status": status,
                    "input_hash": getattr(request.state, "input_hash", None),
                    "prediction": getattr(request.state, "prediction", None),
                    "confidence": getattr(request.state, "confidence", None),
                    "latency_ms": round((perf_counter() - start) * 1000, 3),
                },
            )

    @app.exception_handler(RequestValidationError)
    async def bad_input(request: Request, error: RequestValidationError):
        details = [
            {"location": item["loc"], "message": item["msg"]}
            for item in error.errors()[:10]
        ]
        return JSONResponse(status_code=400, content={"detail": details})

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_path.name}

    @app.post("/predict", response_model=PredictResponse, responses={400: {"description": "Invalid image"}})
    def predict(payload: PredictRequest, request: Request):
        image = preprocess(payload.pixels)
        request.state.input_hash = sha256(image.astype("<f4", copy=False).tobytes()).hexdigest()
        probabilities = app.state.model.probabilities(image)[0]
        prediction = int(probabilities.argmax())
        confidence = float(probabilities[prediction])
        request.state.prediction = prediction
        request.state.confidence = confidence
        app.state.monitor.observe(float(image.mean(dtype=np.float64)))
        return PredictResponse(
            probabilities=probabilities.tolist(), prediction=prediction, confidence=confidence
        )

    return app


app = create_app()
