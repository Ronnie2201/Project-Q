from sqlalchemy import Table, Column, MetaData, String, DateTime, Text, Enum, JSON
import uuid
from datetime import datetime

metadata = MetaData()

data_catalog = Table(
    "data_catalog",
    metadata,
    Column("id", String, primary_key=True, default=lambda: str(uuid.uuid4())),
    Column("source", Text),
    Column("asset", Text, index=True),
    Column("start_t", DateTime),
    Column("end_t", DateTime),
    Column("granularity", Text),
    Column("path", Text),
    Column("checksum", Text),
    Column("created_at", DateTime, default=datetime.utcnow),
)

ingestion_jobs = Table(
    "ingestion_jobs",
    metadata,
    Column("id", String, primary_key=True, default=lambda: str(uuid.uuid4())),
    Column("source", Text),
    Column("status", Enum("pending", "running", "completed", "failed", name="ingestion_status")),
    Column("params", JSON),
    Column("started_at", DateTime),
    Column("finished_at", DateTime),
)
