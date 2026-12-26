from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from services.common.telemetry import instrument_app

app = FastAPI(title="TraceGuard Auth Service", version="0.1.0")
instrument_app(app, "auth-service")


class ValidateRequest(BaseModel):
    user_id: str


@app.get("/health")
async def health():
    return {"service": "auth-service", "status": "healthy"}


@app.post("/validate")
async def validate_user(
    payload: ValidateRequest,
    authorization: str | None = Header(default=None),
):
    if authorization != "Bearer traceguard-demo-token":
        raise HTTPException(status_code=401, detail="Invalid demo token")
    return {"valid": True, "user_id": payload.user_id}
