import sqlite3
import threading
from pathlib import Path

class SQLiteConnectionManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, db_path: str = "storage/sentinel.db"):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(SQLiteConnectionManager, cls).__new__(cls)
                cls._instance._init_db(db_path)
            return cls._instance

    def _init_db(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.local = threading.local()

    def get_connection(self) -> sqlite3.Connection:
        if not hasattr(self.local, "conn") or self.local.conn is None:
            self.local.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self.local.conn.row_factory = sqlite3.Row
            self.local.conn.execute("PRAGMA journal_mode=WAL;")
            self.local.conn.execute("PRAGMA synchronous=NORMAL;")
            self.local.conn.execute("PRAGMA foreign_keys=ON;")
        return self.local.conn

    def close_all(self):
        if hasattr(self.local, "conn") and self.local.conn is not None:
            self.local.conn.close()
            self.local.conn = None
