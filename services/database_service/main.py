import asyncio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from services.common.telemetry import instrument_app

app = FastAPI(title="TraceGuard Database Service", version="0.1.0")
instrument_app(app, "database-service")
failure_enabled = False
orders: list[dict] = []


class OrderRecord(BaseModel):
    order_id: str
    user_id: str
    item: str
    amount: float = Field(gt=0)


@app.get("/health")
async def health():
    if failure_enabled:
        raise HTTPException(status_code=503, detail="Database unavailable")
    return {"service": "database-service", "status": "healthy"}


@app.post("/admin/failure")
async def set_failure(enabled: bool):
    global failure_enabled
    failure_enabled = enabled
    return {"service": "database-service", "failure_enabled": failure_enabled}


@app.post("/orders")
async def save_order(order: OrderRecord):
    if failure_enabled:
        await asyncio.sleep(1.5)
        raise HTTPException(status_code=503, detail="Database connection pool exhausted")
    record = order.model_dump()
    orders.append(record)
    return {"saved": True, "order": record}


@app.get("/orders")
async def list_orders():
    return {"count": len(orders), "orders": orders}
