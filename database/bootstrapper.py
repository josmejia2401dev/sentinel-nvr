import logging
import sqlite3
from pathlib import Path
from database.connection import SQLiteConnectionManager

logger = logging.getLogger("DBBootstrapper")


class DatabaseBootstrapper:
    @staticmethod
    def bootstrap(conn_mgr: SQLiteConnectionManager) -> None:
        conn = conn_mgr.get_connection()
        base_dir = Path(__file__).parent

        try:
            for sql_file in ("schema.sql", "data.sql"):
                script = (base_dir / sql_file).read_text(encoding="utf-8")
                conn.executescript(script)

            for col_sql in (
                "ALTER TABLE face_profiles ADD COLUMN lives_in_house INTEGER DEFAULT 0",
                "ALTER TABLE face_profiles ADD COLUMN relation_tag TEXT DEFAULT ''",
                "ALTER TABLE events ADD COLUMN clip_status TEXT DEFAULT 'disabled'",
            ):
                try:
                    conn.execute(col_sql)
                except sqlite3.OperationalError:
                    pass

            try:
                conn.execute("ALTER TABLE face_embeddings ADD COLUMN source TEXT DEFAULT 'auto'")
                conn.execute(
                    """UPDATE face_embeddings SET source = 'manual'
                       WHERE profile_id IN (SELECT id FROM face_profiles WHERE seen_count = 0)"""
                )
            except sqlite3.OperationalError:
                pass

            conn.commit()
        except Exception as e:
            logger.error(f"Error durante bootstrap SQLite: {e}")