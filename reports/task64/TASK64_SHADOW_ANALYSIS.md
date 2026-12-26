# Task 64 — Shadow Evidence Analysis

- Generated: 2026-12-25T14:32:17.403123+00:00
- Scope: read-only SQLite analysis

## Execution summary

- Records analysed: 14
- Successful: 14
- Failed: 0
- Success rate: 100.0%

## Production-versus-shadow comparison

- Scenario agreement: 9/14 (64.29%)
- Anomaly agreement: 14/14 (100.0%)

Scenario pair counts:

| Production prediction | Shadow prediction | Count |
|---|---|---:|
| database_failure | database_failure | 2 |
| database_failure | normal | 2 |
| database_saturation | database_saturation | 4 |
| database_saturation | normal | 1 |
| network_degradation | database_saturation | 1 |
| network_degradation | network_degradation | 1 |
| network_degradation | payment_latency | 1 |
| normal | normal | 1 |
| payment_latency | payment_latency | 1 |

## Latency

- Total inference p50: 218.793 ms
- Total inference p95: 298.7349 ms
- Classifier p50: 173.4221 ms
- Anomaly detector p50: 34.5648 ms

## Promotion review

- Status: **HOLD_INSUFFICIENT_SHADOW_SAMPLE**
- Minimum observations for review: 100
- Successful observations available: 14
- Note: the default 100-observation trigger is an operational review threshold, not a statistical sufficiency guarantee.
- Independent ground truth available: **No**
- Automatic promotion eligible: **No**
- Recommendation: Do not promote from shadow agreement alone. Review a larger shadow sample and validate against independently adjudicated event labels before any promotion decision.

## Limitations

- Production-versus-shadow agreement is not model accuracy.
- The deployed classifier and Task 60 candidate were trained with different label semantics; scenario disagreement is descriptive only.
- Anomaly agreement is not correctness without independent event labels.
- Synthetic replay inputs are integration evidence, not production ground truth.
- Classifier confidence is a model score, not a calibrated probability.
- The default 100-observation review trigger is an operational triage setting, not a statistical sufficiency guarantee.
