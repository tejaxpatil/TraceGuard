# Cross-Service Telemetry Context for AIOps: A Resilient Shadow-Mode Prototype in TraceGuard

**Author:** [Enter registered author name]  
**Affiliation:** Department of Information Science and Engineering, [Institution]  
**Manuscript status:** Project research-paper draft, December 2026

## Abstract

Microservice failures often create correlated symptoms across dependent components. Event-level anomaly detection and scenario classification can identify unusual telemetry but may confuse faults that produce similar latency and error-rate patterns. This paper presents TraceGuard, a local AIOps prototype that combines distributed observability, event-level machine learning, cross-service feature engineering and shadow-only evaluation. Four FastAPI services are instrumented with OpenTelemetry. Prometheus collects metrics, Jaeger stores and visualises distributed traces, and a FastAPI backend persists telemetry and intelligence results in SQLite. A Random Forest classifier estimates one of six event scenarios, while an Isolation Forest detects anomalous telemetry. A later candidate aggregates peer-service and snapshot-level features and adds missing-service indicators and timestamp-skew tolerance.

On a matched 2,880-record simulator holdout, the event-level candidate achieved 93.85% accuracy, 92.62% balanced accuracy and 89.75% macro F1, compared with 53.85%, 69.25% and 50.93% for the deployed classifier under the same event-level labels. The anomaly candidate achieved 92.05% balanced accuracy, 86.81% precision and 99.17% recall. The resilient cross-service candidate achieved 99.996% mean accuracy under one-peer-missing conditions across five additional simulator seeds and 100% under a one-second peer timestamp skew. A live shadow pipeline accepted bounded snapshot requests, enforced payload-hash idempotency and generated operational monitoring data without replacing production decisions. These results demonstrate technical feasibility in a controlled simulator, but do not establish accuracy on real production incidents.

**Index Terms—** AIOps, microservices, observability, cross-service telemetry, anomaly detection, Random Forest, Isolation Forest, shadow inference.

## I. Introduction

Microservice architectures distribute application behaviour across independently running services. A service can exhibit high latency or errors because of its own resource pressure, a downstream dependency, or a shared network condition. This creates an attribution problem: observed symptoms do not necessarily identify the initiating fault. Observability systems expose metrics and traces that provide complementary views of system behaviour. OpenTelemetry supplies a vendor-neutral instrumentation and collection framework for telemetry signals [1], Prometheus stores and queries timestamped numeric measurements [2], and Jaeger supports distributed trace inspection [3].

TraceGuard investigates how these signals can be combined with machine-learning models for operational triage. The project focuses on a controlled, reproducible local testbed, not a production deployment. Its key architectural decision is to preserve the existing production inference path while candidate models are evaluated in shadow mode.

## II. System Overview

The testbed consists of four FastAPI services: auth, order, payment and database. The order service orchestrates downstream calls and propagates trace context. Prometheus scrapes service metrics. OpenTelemetry spans are exported through an OpenTelemetry Collector to Jaeger. The TraceGuard API accepts telemetry and persists records in SQLite. A React dashboard provides operational views.

The ML subsystem contains a Random Forest scenario classifier and an Isolation Forest anomaly detector. The classifier emits one of six labels: normal, auth CPU spike, database failure, database saturation, network degradation, or payment latency. The anomaly detector operates on numeric service telemetry. A separate cross-service shadow pipeline accepts a complete correlated snapshot request and scores each observed service using peer and snapshot context.

## III. Data and Experimental Design

Task 60 produced 14,400 synthetic records from six event classes. Each scenario context contained 30 runs of 20 time steps, with four service observations per step. The event-level dataset contained 7,200 normal and 7,200 fault observations. Data were divided 60/20/20 by complete runs into training (8,640 records), validation (2,880 records) and holdout (2,880 records). Grouping by complete run reduces leakage between adjacent observations from the same simulated execution.

The matched production-versus-candidate comparison used the same 2,880-record holdout and 36 complete holdout runs. Task 70 then generated five independent simulator seeds, each with 14,400 records, for 72,000 complete-snapshot records per compared model. These seeds were distinct from the Task 67 and Task 69 candidate training seeds. All labels remained simulator-generated.

## IV. Models and Features

### A. Event-level classifier

The scenario classifier is a Random Forest, an ensemble that aggregates predictions from multiple decision trees [4], [6]. Inputs include CPU percentage, memory percentage, latency, error rate, request rate, service identity and engineered numerical interactions. The event-level label audit corrected earlier scenario-context labelling in which healthy service observations could inherit a scenario label merely because they were collected during a fault run.

### B. Anomaly detector

The anomaly detector uses Isolation Forest. The method isolates observations through random feature and split selection; anomalous points tend to be isolated using shorter paths [5], [7]. The Task 60 candidate threshold was selected using the validation split, not the holdout.

### C. Cross-service context

Cross-service features summarise peer CPU, memory, latency, error and request-rate distributions; snapshot-level aggregates; relative metrics; service ranks; coverage; missing-service flags; and timestamp span/skew. Task 69 adds training augmentation for a missing peer and modest timestamp skew. The runtime contract requires at least three of four known services and a timestamp span no greater than 1.25 seconds. It rejects snapshots with fewer services or excessive skew rather than fabricating telemetry.

## V. Results

### A. Matched event-level benchmark

| Metric | Deployed classifier | Task 60 candidate |
|---|---:|---:|
| Accuracy | 53.85% | 93.85% |
| Balanced accuracy | 69.25% | 92.62% |
| Macro F1 | 50.93% | 89.75% |
| Weighted F1 | 52.90% | 94.05% |

The candidate materially improved the matched simulator holdout. Error analysis nevertheless found a 77.08% recall for network degradation in the Task 60 candidate, with confusions toward database saturation and payment latency.

### B. Matched anomaly benchmark

| Metric | Deployed detector | Task 60 candidate |
|---|---:|---:|
| Balanced accuracy | 79.27% | 92.05% |
| Precision | 70.69% | 86.81% |
| Recall | 100.00% | 99.17% |
| Specificity | 58.54% | 84.93% |
| F1 | 82.83% | 92.58% |
| ROC-AUC | 94.44% | 96.67% |

The candidate reduced false positives from 597 to 217 and incurred 12 false negatives, whereas the deployed detector had none on this holdout. The result is therefore a trade-off, not an unconditional dominance claim.

### C. Resilient cross-service candidate

Across five additional simulator seeds, the Task 69 candidate scored 100% on complete aligned snapshots, 100% with a one-second peer skew, and approximately 99.996% when one peer was missing, including the combined missing-peer plus skew condition. The one-peer-missing condition scored only observations that actually existed; no prediction was generated for an absent service.

### D. Live shadow integration

A controlled live replay accepted five snapshots and returned 20 service predictions. A 40-snapshot concurrent load test completed with 40 successful requests and no errors, reaching 5.64 snapshots per second with p95 request latency of 1.33 seconds. A 60-snapshot three-wave soak completed with 60 successful requests and 240 service predictions. The third wave p95 latency was 706 ms, compared with 1,378 ms in the first wave. Final integrated validation passed 29/29 checks; read-only smoke validation passed 24/24 checks. The complete project test suite passed 221 tests.

## VI. Operational Safeguards

The cross-service candidate remains separate from production inference. Snapshot requests are correlated by an explicit `snapshot_id`. The idempotency key combines the identifier with a SHA-256 payload fingerprint. An identical retry returns the persisted result and identifier; a changed payload with the same identifier returns HTTP 409. Snapshot monitoring records non-normal predictions, low confidence, slow inference, missing services and failures as shadow findings. These findings are not treated as confirmed incidents. Related findings can be grouped into episodes using a fixed 300-second window.

The snapshot API applies a 64 KiB request body limit, a process-local limit of 120 requests per minute per client, and security headers. Local development authentication is disabled. Production/staging configuration requires a long API key; the key must not be placed in the browser bundle. A distributed deployment would need a shared rate limiter and an authenticated server-side gateway.

## VII. Discussion

The results show that cross-service context can materially improve scenario separation within the synthetic testbed. The resilient candidate also tolerates the specific missing-peer and timestamp-skew perturbations used during training and evaluation. Its successful integration as a shadow-only pipeline demonstrates that candidate inference can be instrumented, persisted and monitored without changing the existing production decision path.

However, the perfect or near-perfect simulator results must not be interpreted as production accuracy. All seeds share the same simulator family, which may produce strong and repeatable signatures. The live five-scenario replay also exposed residual ambiguity: the auth CPU spike snapshot was labelled as payment latency for the auth service, and one order-service observation in the payment-latency scenario was labelled database saturation. The load tests were local and bounded; they do not establish large-scale capacity.

## VIII. Limitations and Future Work

The study lacks independent field telemetry and independently adjudicated production incident labels. The current snapshot contract is an explicit single-request grouping mechanism, not a general event-time stream join with late-arrival processing. The process-local rate limiter is not suitable for multi-instance deployment. Confidence calibration, broader fault families, real-world missingness patterns, longer-running load tests and authenticated deployment remain future work.

## IX. Conclusion

TraceGuard demonstrates an end-to-end research prototype combining distributed observability, telemetry storage, event-level ML, resilient cross-service features, shadow inference, monitoring and a dashboard. The strongest findings are the improvement of the event-level candidate over the deployed baseline on a matched synthetic holdout, the resilience of the Task 69 candidate under defined simulator perturbations, and successful live integration with idempotency and bounded-load tests. The candidate remains shadow-only pending external evidence and human review.

## References

[1] OpenTelemetry, “Documentation,” https://opentelemetry.io/docs/ (accessed Dec. 26, 2026).

[2] Prometheus Authors, “Overview,” https://prometheus.io/docs/introduction/overview/ (accessed Dec. 26, 2026).

[3] Jaeger Authors, “Architecture,” https://www.jaegertracing.io/docs/2.23/architecture/ (accessed Dec. 26, 2026).

[4] L. Breiman, “Random Forests,” *Machine Learning*, vol. 45, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.

[5] F. T. Liu, K. M. Ting, and Z.-H. Zhou, “Isolation Forest,” in *Proc. 8th IEEE Int. Conf. on Data Mining*, 2008, pp. 413–422, doi: 10.1109/ICDM.2008.17.

[6] scikit-learn Developers, “RandomForestClassifier,” https://scikit-learn.org/1.9.1/modules/generated/sklearn.ensemble.RandomForestClassifier.html (accessed Dec. 26, 2026).

[7] scikit-learn Developers, “IsolationForest,” https://scikit-learn.org/1.9.1/modules/generated/sklearn.ensemble.IsolationForest.html (accessed Dec. 26, 2026).
