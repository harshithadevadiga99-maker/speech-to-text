import os
import re
from datetime import datetime, timezone

from dotenv import load_dotenv
from sqlalchemy import DateTime, String, Text, create_engine
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    sessionmaker,
)

# Load environment variables (only used locally; Render injects its own)
load_dotenv()


def clean_database_url(raw: str) -> str:
    """Tidy up a pasted DATABASE_URL (spaces, quotes, psql prefix, scheme)."""
    url = raw.strip()
    url = re.sub(r"^DATABASE_URL\s*=\s*", "", url)
    url = re.sub(r"^psql\s+", "", url)
    url = url.strip().strip("'").strip('"').strip()
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg2://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return url


def build_database_url():
    """Prefer separate DB_* variables; otherwise fall back to DATABASE_URL."""
    host = os.getenv("DB_HOST", "").strip()
    if host:
        return URL.create(
            drivername="postgresql+psycopg2",
            username=os.getenv("DB_USER", "").strip(),
            password=os.getenv("DB_PASSWORD", ""),  # no encoding needed
            host=host,
            port=int(os.getenv("DB_PORT", "5432")),
            database=os.getenv("DB_NAME", "neondb").strip(),
            query={"sslmode": "require"},
        )
    raw = os.getenv("DATABASE_URL", "sqlite:///./transcripts.db")
    return make_url(clean_database_url(raw))


parsed_url = build_database_url()
is_sqlite = parsed_url.drivername.startswith("sqlite")

# Safe diagnostics: password is always masked
print("DB SOURCE:", "DB_* variables" if os.getenv("DB_HOST") else "DATABASE_URL")
print("DB MASKED URL:", parsed_url.render_as_string(hide_password=True))
print("DB HOST CONFIGURED:", bool(parsed_url.host))

if not is_sqlite and not parsed_url.host:
    raise RuntimeError(
        "No database host found. Set DB_HOST, DB_USER, DB_PASSWORD, DB_NAME "
        "in Render (see Neon > Connect), or paste a full DATABASE_URL."
    )

DATABASE_URL = parsed_url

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