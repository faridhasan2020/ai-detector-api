"""FastAPI app: AI-generated text detection with a fine-tuned DistilBERT."""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from predictor import AIDetector

state: dict = {"detector": None, "error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the predictor ONCE at startup.
    try:
        state["detector"] = AIDetector()
    except Exception as exc:  # keep the API up so /health can report the problem
        state["error"] = str(exc)
    yield
    state["detector"] = None


app = FastAPI(
    title="AI Text Detector API",
    description="Predicts whether a text is HUMAN or AI-generated using DistilBERT fine-tuned on the DAIGT dataset. "
    "Predictions are model estimates, not proof of authorship.",
    version="1.0.0",
    lifespan=lifespan,
)


class EssayInput(BaseModel):
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Text must not be blank")
        return value


class DetectionOutput(BaseModel):
    label: str  # HUMAN or AI
    confidence: float = Field(ge=0.0, le=1.0)  # model score in [0, 1]


@app.get("/")
def root():
    return {
        "name": "AI Text Detector API",
        "description": "Fine-tuned DistilBERT classifier that estimates whether a text is HUMAN or AI-generated.",
        "endpoints": {"health": "GET /health", "predict": "POST /predict", "docs": "GET /docs"},
    }


@app.get("/health")
def health():
    ready = state["detector"] is not None
    body = {"status": "ok" if ready else "unavailable", "model_loaded": ready}
    if state["error"]:
        body["error"] = state["error"]
    return body


@app.post("/predict", response_model=DetectionOutput)
def predict(payload: EssayInput):
    detector = state["detector"]
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Check /health.")
    return detector.predict(payload.text)
