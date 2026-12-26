
import json
from threading import Lock
from contextlib import closing

from backend.app.database import get_connection, initialize_database


class IntelligenceStore:
    def __init__(self, max_results: int = 10_000):
        self.max_results = max_results
        self._lock = Lock()
        initialize_database()

    def add_many(self, results: list[dict]) -> int:
        if not results:
            return 0

        records = [
            (json.dumps(result),)
            for result in results
        ]

        with self._lock:
            with closing(get_connection()) as connection:
                with connection:
                    connection.executemany(
                        "INSERT INTO intelligence_results (payload) VALUES (?)",
                        records,
                    )

                    connection.execute("""
                        DELETE FROM intelligence_results
                        WHERE id NOT IN (
                            SELECT id FROM intelligence_results
                            ORDER BY id DESC
                            LIMIT ?
                        )
                    """, (self.max_results,))

        return len(results)

    def recent(self, limit: int = 100) -> list[dict]:
        with self._lock:
            with closing(get_connection()) as connection:
                rows = connection.execute(
                    """
                    SELECT payload
                    FROM intelligence_results
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

        return [
            json.loads(row[0])
            for row in rows
        ]

    def count(self) -> int:
        with closing(get_connection()) as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM intelligence_results"
            ).fetchone()

        return row[0]


intelligence_store = IntelligenceStore()
