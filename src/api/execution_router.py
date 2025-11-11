from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any
from src.utils.schemas import OrderRequest
from src.execution.router import sanitize_and_submit, get_order_status, list_algos

router = APIRouter()


class OrderResp(BaseModel):
    order_id: str
    estimated_slippage: float


@router.post("/order", response_model=Dict[str, Any])
async def place_order(order: OrderRequest):
    try:
        order_id, slippage = sanitize_and_submit(order.dict())
        return {"order_id": order_id, "estimated_slippage": slippage}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/order/{order_id}")
async def order_status(order_id: str):
    status = get_order_status(order_id)
    if not status:
        raise HTTPException(status_code=404, detail="Order not found")
    return status


@router.get("/algos")
async def algos():
    return list_algos()
