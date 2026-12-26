
import sqlite3
from pathlib import Path
from contextlib import closing


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DATABASE_PATH = DATA_DIR / "traceguard.db"


def get_connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30,
    )
    connection.execute("PRAGMA busy_timeout = 30000")
    return connection



def initialize_database():
    with closing(get_connection()) as connection:
        with connection:
            connection.execute("PRAGMA journal_mode=WAL")

            connection.execute("""
                CREATE TABLE IF NOT EXISTS telemetry_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    payload TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS intelligence_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    payload TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS alert_rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    operator TEXT NOT NULL,
                    threshold REAL NOT NULL,
                    service_name TEXT,
                    predicted_scenario TEXT,
                    cooldown_seconds INTEGER NOT NULL DEFAULT 300,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_triggered_at TEXT
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS alert_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rule_id INTEGER NOT NULL,
                    rule_name TEXT NOT NULL,
                    service_name TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    observed_value REAL NOT NULL,
                    operator TEXT NOT NULL,
                    threshold REAL NOT NULL,
                    predicted_scenario TEXT,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_alert_events_created_at
                ON alert_events(created_at DESC)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_alert_rules_enabled
                ON alert_rules(enabled)
            """)



def check_database():
    with closing(get_connection()) as connection:
        connection.execute("SELECT 1").fetchone()
    return True


def get_database_stats():
    with closing(get_connection()) as connection:
        telemetry_count = connection.execute(
            "SELECT COUNT(*) FROM telemetry_events"
        ).fetchone()[0]

        intelligence_count = connection.execute(
            "SELECT COUNT(*) FROM intelligence_results"
        ).fetchone()[0]

    return {
        "telemetry_records": telemetry_count,
        "intelligence_records": intelligence_count,
    }