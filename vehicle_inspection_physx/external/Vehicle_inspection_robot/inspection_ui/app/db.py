"""DB 경로·연결·초기화. 모든 경로는 이 파일 위치 기준 상대 경로."""
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from app.seed import seed

ROOT = Path(__file__).resolve().parent.parent  # inspection_ui/


def data_dir() -> Path:
    env = os.environ.get("INSPECTION_DATA_DIR")
    return Path(env) if env else ROOT / "data"


def images_dir() -> Path:
    return data_dir() / "images"


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(data_dir() / "inspection.db", check_same_thread=False, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db() -> None:
    data_dir().mkdir(parents=True, exist_ok=True)
    images_dir().mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        conn.executescript((Path(__file__).parent / "schema.sql").read_text(encoding="utf-8"))
        seed(conn)


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm_plate(plate: str) -> str:
    return re.sub(r"\s+", "", plate or "")
