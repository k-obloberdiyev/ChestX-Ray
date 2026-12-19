import os
from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker

# Default: chest_xray.db in the project root. Override with AVICENNA_DB_PATH (the test suite does,
# so tests never touch the real database).
DEFAULT_DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "chest_xray.db"))
DB_PATH = os.environ.get("AVICENNA_DB_PATH", DEFAULT_DB_PATH)
SQLALCHEMY_DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False}
)

_APOSTROPHES = str.maketrans(dict.fromkeys("‘’ʻʼ`", "'"))


def search_key(text):
    """Form used to compare names: any case in any alphabet, and one sign for the Uzbek o' / g' letters."""
    return (text or "").lower().translate(_APOSTROPHES)


@event.listens_for(engine, "connect")
def _add_search_key(connection, _record):
    # SQLite's own lower() changes only A-Z, so "иванов" would never find "Иванов"
    connection.create_function("search_key", 1, search_key, deterministic=True)


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    """FastAPI Dependency for database session management."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
