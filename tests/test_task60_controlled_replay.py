from ml_engine.evaluation.run_task60_controlled_replay import (
    SCENARIOS,
    build_replay_dataset,
    split_by_run,
)


def test_replay_is_reproducible_and_has_expected_record_count():
    first = build_replay_dataset(runs_per_scenario=5, steps_per_run=2, seed=123)
    second = build_replay_dataset(runs_per_scenario=5, steps_per_run=2, seed=123)
    assert len(first) == len(SCENARIOS) * 5 * 2 * 4
    assert first.equals(second)


def test_service_level_labels_follow_status_and_scenario_context():
    frame = build_replay_dataset(runs_per_scenario=5, steps_per_run=2, seed=123)
    assert (frame.loc[frame.status == "healthy", "event_scenario"] == "normal").all()
    assert (
        frame.loc[frame.status == "degraded", "event_scenario"]
        == frame.loc[frame.status == "degraded", "scenario_context"]
    ).all()
    assert (frame.is_anomaly == (frame.status == "degraded").astype(int)).all()


def test_fault_scenarios_affect_expected_services():
    frame = build_replay_dataset(runs_per_scenario=5, steps_per_run=2, seed=123)
    expected = {
        "normal": set(),
        "database_failure": {"database-service", "order-service", "payment-service"},
        "database_saturation": {"database-service", "order-service", "payment-service"},
        "payment_latency": {"payment-service"},
        "auth_cpu_spike": {"auth-service"},
        "network_degradation": {"auth-service", "order-service", "payment-service", "database-service"},
    }
    for scenario, affected_services in expected.items():
        observed = set(
            frame.loc[
                (frame.scenario_context == scenario) & (frame.status == "degraded"),
                "service_name",
            ].unique()
        )
        assert observed == affected_services


def test_split_keeps_complete_runs_disjoint():
    frame = build_replay_dataset(runs_per_scenario=10, steps_per_run=2, seed=123)
    train, validation, holdout = split_by_run(frame, seed=123)
    train_ids = set(train.run_id)
    validation_ids = set(validation.run_id)
    holdout_ids = set(holdout.run_id)
    assert not (train_ids & validation_ids)
    assert not (train_ids & holdout_ids)
    assert not (validation_ids & holdout_ids)
    assert len(train) + len(validation) + len(holdout) == len(frame)


def test_same_batch_services_share_timestamp():
    frame = build_replay_dataset(runs_per_scenario=5, steps_per_run=2, seed=123)
    sizes = frame.groupby(["run_id", "step_index"]).agg(
        services=("service_name", "nunique"), timestamps=("timestamp", "nunique")
    )
    assert (sizes.services == 4).all()
    assert (sizes.timestamps == 1).all()
