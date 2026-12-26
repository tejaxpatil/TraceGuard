import os
import uuid
import httpx
from fastapi import FastAPI, HTTPException, Header
from opentelemetry import trace
from pydantic import BaseModel, Field
from services.common.telemetry import instrument_app

app = FastAPI(title="TraceGuard Order Service", version="0.1.0")
instrument_app(app, "order-service")
tracer = trace.get_tracer("traceguard.order")


AUTH_URL = os.getenv("TRACEGUARD_AUTH_URL", "http://127.0.0.1:8001")
PAYMENT_URL = os.getenv("TRACEGUARD_PAYMENT_URL", "http://127.0.0.1:8002")
DATABASE_URL = os.getenv("TRACEGUARD_DATABASE_URL", "http://127.0.0.1:8003")


class CreateOrderRequest(BaseModel):
    user_id: str = Field(min_length=1)
    item: str = Field(min_length=1)
    amount: float = Field(gt=0)


@app.get("/health")
async def health():
    return {"service": "order-service", "status": "healthy"}


@app.post("/orders")
async def create_order(
    payload: CreateOrderRequest,
    authorization: str | None = Header(default=None),
):
    order_id = str(uuid.uuid4())[:8]

    with tracer.start_as_current_span("orders.create") as span:
        span.set_attribute("order.id", order_id)
        span.set_attribute("order.amount", payload.amount)

        timeout = httpx.Timeout(5.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                auth_response = await client.post(
                    f"{AUTH_URL}/validate",
                    json={"user_id": payload.user_id},
                    headers={"Authorization": authorization or ""},
                )
                auth_response.raise_for_status()

                payment_response = await client.post(
                    f"{PAYMENT_URL}/charge",
                    json={"order_id": order_id, "amount": payload.amount},
                )
                payment_response.raise_for_status()

                database_response = await client.post(
                    f"{DATABASE_URL}/orders",
                    json={
                        "order_id": order_id,
                        "user_id": payload.user_id,
                        "item": payload.item,
                        "amount": payload.amount,
                    },
                )
                database_response.raise_for_status()

            except httpx.HTTPStatusError as exc:
                dependency = exc.request.url.host
                span.set_attribute("dependency.failure", dependency)
                span.set_attribute("dependency.status_code", exc.response.status_code)
                raise HTTPException(
                    status_code=502,
                    detail={
                        "message": "Order workflow failed in a downstream service",
                        "dependency": dependency,
                        "upstream_status": exc.response.status_code,
                        "upstream_detail": exc.response.text,
                        "order_id": order_id,
                    },
                ) from exc
            except httpx.RequestError as exc:
                span.set_attribute("dependency.connection_error", True)
                raise HTTPException(
                    status_code=503,
                    detail=f"Could not reach a downstream service: {exc}",
                ) from exc

        return {
            "order_id": order_id,
            "order_status": "created",
            "payment": payment_response.json(),
            "persistence": database_response.json(),
        }
