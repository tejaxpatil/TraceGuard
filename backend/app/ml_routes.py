
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.ml_dependencies import get_intelligence_engine


router = APIRouter(
    prefix="/api/v1/intelligence",
    tags=["Intelligence"],
)


class TelemetryInput(BaseModel):
    cpu_percent: float = Field(ge=0, le=100)
    memory_percent: float = Field(ge=0, le=100)
    latency_ms: float = Field(ge=0)
    error_rate: float = Field(ge=0, le=1)
    request_rate: float = Field(ge=0)
    service_name: str


@router.post("/predict")
def predict_scenario(telemetry: TelemetryInput):
    try:
        engine = get_intelligence_engine()

        result = engine.scenario_classifier.predict(
            telemetry.model_dump()
        )

        return {
            "success": True,
            "prediction": result,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}",
        )


@router.post("/analyze")
def analyze_telemetry(telemetry: TelemetryInput):
    try:
        engine = get_intelligence_engine()

        result = engine.analyze(telemetry.model_dump())

        return {
            "success": True,
            "intelligence": result,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Intelligence analysis failed: {str(exc)}",
        )
