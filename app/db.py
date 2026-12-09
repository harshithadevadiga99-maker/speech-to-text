
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from sqlalchemy import DateTime, String, Text, create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    sessionmaker,
)

# Load environment variables
load_dotenv()

# Read database URL
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///./transcripts.db"
)

# Convert legacy PostgreSQL URL format
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace(
        "postgres://",
        "postgresql+psycopg2://",
        1
    )

# Parse database URL for diagnostics
parsed_url = make_url(DATABASE_URL)

print("DATABASE URL PRESENT:", bool(os.getenv("DATABASE_URL")))
print("DATABASE HOST CONFIGURED:", bool(parsed_url.host))
print("DATABASE NAME CONFIGURED:", bool(parsed_url.database))
print("DATABASE PORT CONFIGURED:", bool(parsed_url.port))
print(
    "DATABASE SSL MODE:",
    parsed_url.query.get("sslmode", "not specified")
)

# Configure database connection
connect_args = (
    {"check_same_thread": False}
    if DATABASE_URL.startswith("sqlite")
    else {}
)

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True
)

SessionLocal = sessionmaker(
    bind=engine,
    expire_on_commit=False
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Transcription(Base):
    __tablename__ = "transcriptions"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200), default="")
    text: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        onupdate=utcnow
    )


def init_db() -> None:
    Base.metadata.create_all(engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
