import os
import re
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

# Load environment variables (only used locally; Render injects its own)
load_dotenv()


def clean_database_url(raw: str) -> str:
    """Tidy up a pasted DATABASE_URL.

    Handles common copy/paste mistakes:
      - leading/trailing spaces or newlines
      - wrapping quotes
      - a "DATABASE_URL=" prefix
      - a "psql '...'" prefix from Neon's copy snippet
    """
    url = raw.strip()

    # Remove "DATABASE_URL=" if the name was pasted into the value
    url = re.sub(r"^DATABASE_URL\s*=\s*", "", url)

    # Remove "psql " prefix
    url = re.sub(r"^psql\s+", "", url)

    # Remove wrapping quotes
    url = url.strip().strip("'").strip('"').strip()

    # Normalise legacy scheme
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg2://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)

    return url


# Read database URL
DATABASE_URL = clean_database_url(
    os.getenv("DATABASE_URL", "sqlite:///./transcripts.db")
)

# Parse database URL for diagnostics (never print the password)
parsed_url = make_url(DATABASE_URL)
is_sqlite = DATABASE_URL.startswith("sqlite")

print("DATABASE URL PRESENT:", bool(os.getenv("DATABASE_URL")))
print("DATABASE DRIVER:", parsed_url.drivername)
print("DATABASE HOST CONFIGURED:", bool(parsed_url.host))
print("DATABASE NAME CONFIGURED:", bool(parsed_url.database))
print("DATABASE PORT CONFIGURED:", bool(parsed_url.port))
print(
    "DATABASE SSL MODE:",
    parsed_url.query.get("sslmode", "not specified"),
)

# Fail fast with a readable message instead of a long traceback
if not is_sqlite and not parsed_url.host:
    raise RuntimeError(
        "DATABASE_URL has no host. Paste the full Neon connection string "
        "(postgresql://user:pass@ep-xxxx.neon.tech/dbname?sslmode=require) "
        "with no quotes, no spaces and no 'psql' prefix. "
        "If the password has special characters (@ # / :), URL-encode them."
    )

# Configure database connection
connect_args = {"check_same_thread": False} if is_sqlite else {}

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
    pool_recycle=300,  # recycle connections so idle Neon suspends don't break them
)

SessionLocal = sessionmaker(
    bind=engine,
    expire_on_commit=False,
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
        default=utcnow,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        onupdate=utcnow,
    )


def init_db() -> None:
    Base.metadata.create_all(engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()