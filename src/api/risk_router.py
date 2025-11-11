from fastapi import APIRouter, HTTPException, Header
from pydantic import BaseModel
from typing import Dict, Any
from src.risk.manager import RiskManager

router = APIRouter()
_risk = RiskManager()


class OverrideReq(BaseModel):
    limit_id: str
    new_value: float
    reason: str


@router.get("/limits")
async def limits():
    return _risk.get_limits()


@router.post("/override")
async def override(req: OverrideReq, x_api_key: str = Header(None)):
    if not x_api_key or x_api_key != "admin-key":
        raise HTTPException(status_code=401, detail="Unauthorized")
    _risk.override_limit(req.limit_id, req.new_value, req.reason)
    return {"status": "ok"}


class SimReq(BaseModel):
    portfolio: Dict[str, float]
    shock_params: Dict[str, Any]


@router.post("/simulate")
async def simulate(req: SimReq):
    return _risk.simulate(req.portfolio, req.shock_params)
