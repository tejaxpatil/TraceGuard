
import json
from threading import Lock
from contextlib import closing

from backend.app.database import get_connection, initialize_database
from backend.app.schemas import TelemetryEvent


class InMemoryTelemetryStore:
    def __init__(self, max_events: int = 10_000):
        self.max_events = max_events
        self._lock = Lock()
        initialize_database()

    def add_many(self, events: list[TelemetryEvent]) -> int:
        if not events:
            return 0

        records = [
            (event.model_dump_json(),)
            for event in events
        ]

        with self._lock:
            with closing(get_connection()) as connection:
                with connection:
                    connection.executemany(
                        "INSERT INTO telemetry_events (payload) VALUES (?)",
                        records,
                    )

                    connection.execute("""
                        DELETE FROM telemetry_events
                        WHERE id NOT IN (
                            SELECT id FROM telemetry_events
                            ORDER BY id DESC
                            LIMIT ?
                        )
                    """, (self.max_events,))

        return len(events)

    def recent(self, limit: int = 100) -> list[TelemetryEvent]:
        with self._lock:
            with closing(get_connection()) as connection:
                rows = connection.execute(
                    """
                    SELECT payload
                    FROM telemetry_events
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

        return [
            TelemetryEvent.model_validate(json.loads(row[0]))
            for row in rows
        ]

    def count(self) -> int:
        with closing(get_connection()) as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM telemetry_events"
            ).fetchone()

        return row[0]


telemetry_store = InMemoryTelemetryStore()
