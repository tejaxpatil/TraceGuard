import sqlite3
from concurrent.futures import ThreadPoolExecutor

from backend.app import snapshot_shadow_store as store_module


def _isolated_store(tmp_path, monkeypatch):
    database_path = tmp_path / "task74_snapshot_store.db"

    def connect():
        connection = sqlite3.connect(database_path, timeout=30)
        connection.execute("PRAGMA busy_timeout=30000")
        return connection

    monkeypatch.setattr(store_module, "get_connection", connect)
    store_module.initialize_snapshot_shadow_storage()
    return store_module.snapshot_shadow_store


def _result(index):
    return {
        "status": "success",
        "snapshot_id": f"task74-test-{index}",
        "service_count": 4,
        "duration_ms": 10.0 + index / 100.0,
        "inference": {"predictions": []},
    }


def test_store_prunes_to_configured_limit_at_retention_checkpoint(tmp_path, monkeypatch):
    store = _isolated_store(tmp_path, monkeypatch)
    monkeypatch.setattr(store_module, "MAX_RECORDS", 10)

    for index in range(100):
        store.add_result(_result(index))

    listing = store.list_results(limit=20)
    stats = store.get_stats()
    assert listing["total"] == 10
    assert len(listing["results"]) == 10
    assert listing["results"][0]["snapshot_id"] == "task74-test-99"
    assert stats["retention_limit"] == 10


def test_store_accepts_concurrent_writes_without_losing_records(tmp_path, monkeypatch):
    store = _isolated_store(tmp_path, monkeypatch)
    with ThreadPoolExecutor(max_workers=4) as executor:
        saved = list(executor.map(store.add_result, (_result(i) for i in range(80))))

    assert len(saved) == 80
    assert len({item["id"] for item in saved}) == 80
    assert store.get_stats()["total_snapshots"] == 80
