from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any
from src.strategy.orchestrator import StrategyOrchestrator

router = APIRouter()
_orch = StrategyOrchestrator()


class StartReq(BaseModel):
    strategy_id: str
    mode: str = "paper"


class StopReq(BaseModel):
    strategy_id: str


@router.post("/start")
async def start_strategy(req: StartReq):
    try:
        _orch.start(req.strategy_id, req.mode)
        return {"strategy_id": req.strategy_id, "status": "started"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/stop")
async def stop_strategy(req: StopReq):
    _orch.stop(req.strategy_id)
    return {"strategy_id": req.strategy_id, "status": "stopped"}


@router.get("/status")
async def status(strategy_id: str):
    status = _orch.status(strategy_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    return status
