from fastapi import APIRouter, HTTPException, Body, Query
from typing import List, Optional
from datetime import datetime
from src.data.normalize.schema import OHLCVModel, TickModel
from src.utils.schemas import HealthResponse
import pandas as pd
from pydantic import BaseModel, Field

router = APIRouter()


class IngestRequest(BaseModel):
    source: str
    asset: str
    start: datetime
    end: datetime
    params: Optional[dict] = Field(default_factory=dict)


# very small in-memory sample dataset for demo
_SAMPLE_DF = pd.DataFrame(
    [
        {"timestamp": datetime(2021, 1, 1, 0, 0), "asset": "ABC", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000},
        {"timestamp": datetime(2021, 1, 1, 0, 1), "asset": "ABC", "open": 100.5, "high": 101.5, "low": 100.0, "close": 101.0, "volume": 800},
    ]
)


@router.get("/historical", response_model=List[dict])
async def historical(asset: str = Query(...), start: datetime = Query(...), end: datetime = Query(...)):
    # simple filter on sample df
    df = _SAMPLE_DF[_SAMPLE_DF["asset"] == asset]
    df = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)]
    return df.to_dict(orient="records")


@router.get("/quote", response_model=dict)
async def quote(asset: str = Query(...)):
    # return last row for asset
    df = _SAMPLE_DF[_SAMPLE_DF["asset"] == asset]
    if df.empty:
        raise HTTPException(status_code=404, detail="Asset not found")
    row = df.iloc[-1]
    return {"asset": asset, "timestamp": row["timestamp"], "price": row["close"], "volume": row["volume"]}


@router.post("/ingest", response_model=dict)
async def ingest(req: IngestRequest):
    # For demo: register ingestion job and return ID
    if req.start >= req.end:
        raise HTTPException(status_code=400, detail="start must be before end")
    job_id = f"ingest_{req.source}_{req.asset}_{int(req.start.timestamp())}"
    return {"job_id": job_id, "status": "registered"}
