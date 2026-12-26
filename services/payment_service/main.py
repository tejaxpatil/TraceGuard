import asyncio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from services.common.telemetry import instrument_app

app = FastAPI(title="TraceGuard Payment Service", version="0.1.0")
instrument_app(app, "payment-service")
failure_enabled = False


class ChargeRequest(BaseModel):
    order_id: str
    amount: float = Field(gt=0)


@app.get("/health")
async def health():
    return {"service": "payment-service", "status": "healthy"}


@app.post("/admin/failure")
async def set_failure(enabled: bool):
    global failure_enabled
    failure_enabled = enabled
    return {"service": "payment-service", "failure_enabled": failure_enabled}


@app.post("/charge")
async def charge(payload: ChargeRequest):
    if failure_enabled:
        await asyncio.sleep(1.5)
        raise HTTPException(status_code=503, detail="Payment processor unavailable")
    return {
        "order_id": payload.order_id,
        "payment_status": "approved",
        "amount": payload.amount,
        "transaction_id": f"demo-{payload.order_id}",
    }
