from sqlalchemy import Table, Column, MetaData, String, Float, DateTime, Text
import uuid
from datetime import datetime

metadata = MetaData()

execution_orders = Table(
    "execution_orders",
    metadata,
    Column("id", String, primary_key=True, default=lambda: str(uuid.uuid4())),
    Column("strategy_id", Text),
    Column("order_id", Text, index=True),
    Column("asset", Text),
    Column("side", Text),
    Column("size", Float),
    Column("price", Float),
    Column("status", Text),
    Column("submitted_at", DateTime, default=datetime.utcnow),
    Column("completed_at", DateTime),
)

execution_fills = Table(
    "execution_fills",
    metadata,
    Column("id", String, primary_key=True, default=lambda: str(uuid.uuid4())),
    Column("execution_order_id", Text),
    Column("broker_order_id", Text),
    Column("fill_size", Float),
    Column("fill_price", Float),
    Column("fee", Float),
    Column("timestamp", DateTime, default=datetime.utcnow),
)
