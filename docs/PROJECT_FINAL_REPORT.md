# TraceGuard: An AI-Driven AIOps Platform for Cross-Service Anomaly Detection and Resilient Shadow Analysis

**Final-year project report — December 2026**

- Student: [Enter registered student name]
- Department: Information Science and Engineering
- Institution: [Enter institution]
- Project guide: [Enter guide name]
- Academic year: [Enter academic year]

> **Evidence note.** This report is based on the supplied TraceGuard project source, its committed task documentation and generated evaluation reports, the two Task 83 validation reports, and the full-suite result supplied by the project owner (221 passed). Results labelled synthetic or simulator-based must not be presented as real production accuracy.

## Abstract

TraceGuard is a local, research-oriented AIOps prototype designed to collect and observe telemetry from a small microservice environment, detect anomalous behaviour, estimate fault scenarios, and support investigation through a web dashboard. The platform combines four instrumented FastAPI services, OpenTelemetry-based distributed tracing, Prometheus metrics, Jaeger trace visualisation, a FastAPI ingestion and intelligence backend, SQLite persistence, machine-learning inference, and a React dashboard.

The project evolved from event-level anomaly and scenario classification toward cross-service context modelling. The baseline classifier is a Random Forest and the anomaly detector is an Isolation Forest. A controlled replay dataset of 14,400 synthetic telemetry records was produced from six event classes and split by complete replay runs. On a 2,880-record holdout, the Task 60 event-level candidate classifier achieved 93.85% accuracy, 92.62% balanced accuracy and 89.75% macro F1. The Task 60 anomaly candidate achieved 92.05% balanced accuracy, 86.81% precision and 99.17% recall. Later experiments introduced peer-service and snapshot-level features. A resilient cross-service candidate accepted snapshots with at least three of four services and a timestamp span no greater than 1.25 seconds. In five additional simulator seeds, the Task 69 candidate achieved approximately 99.996% accuracy when one peer was missing and 100% when one peer was skewed by one second. These results remain simulator-family results, not independently verified production accuracy.

The live shadow pathway was integrated without replacing production inference. It supports explicit snapshot correlation, payload-hash idempotency, bounded request size, rate limiting, monitoring findings, correlated episodes and a dashboard view. A 60-snapshot multi-wave soak completed with no rejected or failed requests; the third wave had a 706 ms p95 latency. Final live validation passed 29 of 29 checks, and a read-only smoke validation passed 24 of 24 checks. The complete pytest suite passed 221 tests. The candidate remains in shadow mode and has not been promoted to production.

**Keywords:** AIOps, microservices, observability, anomaly detection, Random Forest, Isolation Forest, cross-service telemetry, shadow inference, distributed tracing.

## 1. Introduction

Modern applications are commonly distributed across services. A fault in one component can produce symptoms in downstream services, making it difficult to distinguish an initiating fault from its secondary effects. AIOps approaches use operational telemetry and analytical models to assist detection and triage. TraceGuard explores this approach in a controlled local environment.

The system is intentionally built as a demonstrable prototype. It generates synthetic telemetry, instruments four cooperating services, collects metrics and traces, persists application data, runs anomaly and scenario models, and exposes results through a dashboard. The project also separates candidate-model shadow evaluation from the existing production decision path so that experiments do not silently change production alerts or inference.

## 2. Problem Statement

Single-service telemetry can be ambiguous. Elevated latency may result from a local service bottleneck, a downstream dependency, or network degradation. A classifier trained only on event-level features may confuse similar symptoms. In addition, cross-service modelling requires a defensible way to align observations into a common snapshot and to handle missing or delayed peer telemetry.

TraceGuard addresses the following problem: **How can telemetry from a small set of instrumented services be collected, correlated, analysed, and presented in a way that supports anomaly detection and scenario triage while preserving the existing production decision path during model experimentation?**

## 3. Objectives and Scope

### 3.1 Objectives

1. Instrument four FastAPI microservices and demonstrate downstream request tracing.
2. Collect service metrics and distributed traces with Prometheus, OpenTelemetry Collector and Jaeger.
3. Ingest telemetry through FastAPI and persist operational records in SQLite.
4. Train and evaluate event-level scenario and anomaly models using synthetic telemetry.
5. engineer cross-service snapshot features and test a resilient candidate under missing-peer and timestamp-skew conditions.
6. Add a shadow-only live snapshot path with correlation, idempotency, monitoring and a dashboard.
7. Validate reliability, API input handling, security defaults and system integration.

### 3.2 Scope boundaries

The platform is a local development and research prototype. It does not process real customer traffic, real payments, or independently adjudicated production incidents. Its model labels come from the simulator. The cross-service candidate remains shadow-only. The live snapshot API uses an explicit single-request snapshot contract; it is not a general asynchronous event-time stream join. The Task 82 rate limiter is process-local, and local development runs without API-key authentication.

## 4. Related Technologies and Background

OpenTelemetry provides vendor-neutral instrumentation and collection for telemetry signals such as traces, metrics and logs [1]. Prometheus stores numeric measurements as timestamped time series and supports label-based querying and HTTP scraping [2]. Jaeger provides distributed tracing components and query interfaces for inspecting traces and spans [3].

Random Forests combine multiple decision trees and aggregate their outputs; the method was formalised by Breiman [4]. Isolation Forest identifies observations that are easier to isolate using random feature splits [5]. The project uses the corresponding scikit-learn estimators and pipelines [6], [7]. These tools are used as practical building blocks, not as claims that a particular model is universally optimal for AIOps.

## 5. System Architecture

TraceGuard has four main layers:

1. **Service layer:** auth-service, order-service, payment-service and database-service, implemented as separate FastAPI applications.
2. **Observability layer:** OpenTelemetry instrumentation and Collector for traces, Jaeger for trace inspection, and Prometheus for service/API metrics.
3. **Intelligence and persistence layer:** FastAPI ingestion and snapshot routes, production inference, shadow candidate inference, SQLite stores, alert/incident workflow and shadow monitoring.
4. **Presentation layer:** React, Vite, TypeScript and Tailwind dashboard for overview, telemetry, intelligence, alerts, incidents and shadow snapshots/findings.

### 5.1 Main data paths

- Service metrics are scraped by Prometheus from `/metrics` endpoints.
- Distributed spans are exported through the OpenTelemetry Collector to Jaeger.
- Telemetry events are sent to the TraceGuard API on port 8000 and stored in SQLite.
- The legacy production event pipeline invokes the deployed classifier and anomaly detector and continues to drive production alerts.
- The cross-service shadow endpoint accepts one correlated snapshot request, validates its service set and timestamp span, computes cross-service features, runs the Task 69 candidate, and persists the result in separate shadow storage.
- Shadow monitoring evaluates new snapshot results, creates findings and groups related findings into episodes. The dashboard reads these APIs independently of production alerting.

### 5.2 Snapshot contract

A snapshot contains three or four distinct known service events and an explicit `snapshot_id`. Events must be timezone-aware and their timestamp span must not exceed 1.25 seconds. The request limit is four events. If fewer than three services are present or timestamp skew exceeds the limit, the snapshot is rejected. The model does not fabricate data for an absent service.

### 5.3 Idempotency

The snapshot store identifies a request using `snapshot_id` and a SHA-256 digest of the payload. An identical retry returns the previously persisted result and identifier. Reusing the same identifier with a changed payload returns HTTP 409. Live checks verified identical first/retry identifiers and a 409 response for a modified payload.

## 6. Implementation

### 6.1 Technology stack

| Layer | Technology |
|---|---|
| API and services | Python 3.12, FastAPI, Uvicorn |
| ML and data | scikit-learn 1.9.1, pandas 3.1.1, NumPy 2.5.5, joblib |
| Persistence | SQLite |
| Frontend | React, Vite, TypeScript, Tailwind CSS |
| Observability | OpenTelemetry Collector, Jaeger, Prometheus |
| Packaging/runtime | Docker Compose plus local service processes |

### 6.2 Machine-learning pipeline

The baseline event-level classifier estimates one of six scenarios: `auth_cpu_spike`, `database_failure`, `database_saturation`, `network_degradation`, `normal`, and `payment_latency`. Features include CPU, memory, latency, error rate, request rate, service identity and engineered numeric interactions. The anomaly detector uses numeric telemetry features and an Isolation Forest.

The cross-service pipeline aggregates peer and snapshot statistics, relative service metrics, service coverage and missing-service indicators. The resilient Task 69 model was trained with missing-peer and timestamp-skew augmentation. It is evaluated offline and loaded only by the shadow snapshot engine.

### 6.3 Shadow monitoring and correlation

New shadow snapshot results can create findings for non-normal predictions, low confidence, slow inference, missing peers, rejected snapshots and inference failures. Non-normal candidate output is explicitly not a confirmed incident. Related findings are grouped into fixed-window episodes, with a 300-second correlation window. Original findings remain available for audit.

### 6.4 Security and operational controls

The snapshot API enforces a default 64 KiB request-body limit and a default process-local rate limit of 120 requests per minute per client. It adds `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` and `Cache-Control: no-store`. Development mode does not require an API key so the local dashboard works. Production/staging configuration requires a 32-character or longer key. The key must not be placed in the browser bundle. A multi-instance deployment would require a shared limiter and a trusted authentication bridge or gateway.

## 7. Dataset and Experimental Design

Task 60 generated 14,400 records using 30 runs per scenario, 20 steps per run, six event classes and four services. Event-level distribution was 7,200 normal and 7,200 fault records. The split was 60/20/20 by complete replay runs: 8,640 training records, 2,880 validation records and 2,880 holdout records. Splitting whole runs reduces leakage between adjacent time steps from the same simulated run.

The Task 65 matched benchmark evaluated production and Task 60 candidate models on the same 2,880-record holdout comprising 36 complete runs. The holdout labels were generated by the TraceGuard simulator. They are not independently adjudicated real-world fault labels.

Task 70 generated five new simulator seeds, each with 14,400 complete records, for a total of 72,000 records per complete-snapshot model comparison. Evaluation seeds were distinct from the candidate training seeds. The simulator family remained the same.

## 8. Results

### 8.1 Matched event-level classifier benchmark

| Metric | Deployed production classifier | Task 60 candidate |
|---|---:|---:|
| Accuracy | 53.85% | **93.85%** |
| Balanced accuracy | 69.25% | **92.62%** |
| Macro F1 | 50.93% | **89.75%** |
| Weighted F1 | 52.90% | **94.05%** |

The candidate showed a substantial improvement on this matched synthetic holdout. Earlier error analysis found network-degradation recall of 77.08% for the Task 60 candidate, with many errors mapped to database saturation or payment latency. Cross-service context was introduced to address those overlaps.

### 8.2 Matched anomaly-detection benchmark

| Metric | Deployed production detector | Task 60 candidate |
|---|---:|---:|
| Balanced accuracy | 79.27% | **92.05%** |
| Precision | 70.69% | **86.81%** |
| Recall | **100.00%** | 99.17% |
| Specificity | 58.54% | **84.93%** |
| F1 | 82.83% | **92.58%** |
| ROC-AUC | 94.44% | **96.67%** |
| False positives | 597 | **217** |
| False negatives | **0** | 12 |

The candidate produced fewer false positives and higher balanced accuracy, while missing 12 fault records that the production detector flagged. These trade-offs need to be considered in any future promotion review.

### 8.3 Cross-service candidate and robustness

Task 67 achieved 100% on its 2,880-record simulator holdout. Task 69 added resilience to missing-peer and skewed-timestamp snapshots. On its holdout, Task 69 scored 100% on complete snapshots, one-peer-missing snapshots, one-peer-one-second-skew snapshots, and their combined condition. Task 70 evaluated frozen candidates across five additional simulator seeds: Task 69 achieved 99.9963% mean accuracy when one peer was missing, 100% with one peer skewed by one second, and 99.9963% with both conditions. The minimum service requirement was three, and the maximum timestamp span was 1.25 seconds.

These unusually high results should be interpreted cautiously. The same simulator family generated the labels and the evaluation scenarios. The model may be learning highly distinctive simulator-specific cross-service signatures. External operational data is required before making field-accuracy claims.

### 8.4 Live integration and operational tests

| Test | Observed result |
|---|---|
| First live snapshot | Three-service request accepted; three predictions returned; 231.5 ms measured duration |
| Controlled live replay | 5/5 snapshots accepted; 20/20 service predictions returned |
| Task 74 load test | 40/40 snapshots successful; 160 predictions; 4 workers; 5.64 snapshots/s; p95 1,328.86 ms |
| Task 75 three-wave soak | 60/60 successful; 240 predictions; 4 workers; p95 fell from 1,377.75 ms to 706.41 ms by wave 3 |
| Idempotency | Identical retry returned same persisted ID; changed payload returned HTTP 409 |
| Task 83 live validation | 29/29 checks passed |
| Task 83 read-only validation | 24/24 checks passed |
| Complete Python suite | 221 passed; one Starlette/httpx deprecation warning |

The Task 73 live scenario replay showed useful but imperfect per-service diagnosis: normal, network degradation and database saturation behaved as expected in that small replay; payment-latency symptoms caused one order-service prediction to be labelled database saturation; and the auth CPU spike was mislabelled as payment latency for the auth service. This confirms that successful pipeline operation is not equivalent to perfect live diagnosis.

## 9. Discussion

The matched event-level benchmark supports the value of corrected event-level labels and run-separated evaluation. Cross-service features improved simulator holdout classification further and the resilient candidate handled the defined missing-peer and timestamp-skew perturbations. Operational integration was completed without changing the production classifier, anomaly detector, production alert rules or production telemetry counts.

At the same time, simulator-generated results cannot establish real-world accuracy. The strong cross-service scores require external validation. Live scenario replay exposed a few ambiguous per-service predictions. Load tests were bounded local tests, with p95 latency around 0.7–1.4 seconds under four concurrent clients. The API uses a single-request snapshot contract rather than a general event-time aggregation service.

## 10. Limitations and Risks

1. **Synthetic evidence:** all model labels and controlled fault patterns are simulator-generated. No independently labelled production incident dataset is included.
2. **Simulator-family generalisation:** multiple seeds are distinct, but share the same simulator design and fault-generation logic.
3. **Live classification ambiguity:** small live replay results included payment-latency and auth-CPU misclassifications.
4. **Snapshot correlation:** the first live design requires explicit snapshot identity; it is not a general asynchronous stream join.
5. **Latency and scale:** load/soak tests were local and bounded. They do not establish multi-host or production capacity.
6. **Security:** local development runs without API-key authentication. The in-memory rate limiter is process-local. External deployment needs a shared limiter, network restrictions and server-side authentication.
7. **Candidate status:** Task 69 remains shadow-only and has not been promoted to production.
8. **Monitoring history:** findings and episodes are generated from new observations; historic snapshot history was not backfilled automatically.

## 11. Conclusion

TraceGuard demonstrates an integrated AIOps prototype that connects microservice instrumentation, distributed observability, telemetry persistence, event-level ML inference, cross-service snapshot analysis, shadow monitoring and a web dashboard. The project progressed from baseline models to a resilient cross-service candidate with explicit correlation and idempotency. A full regression run passed 221 tests, and final live validation passed 29 of 29 checks, with a separate 24-check read-only run also passing.

The strongest experimental result is the high performance of the Task 69 candidate on multiple seeds of the same synthetic simulator family. That result is promising for the controlled environment but is not production proof. The candidate appropriately remains in shadow mode. The next research step should be independent field telemetry, a rigorous event-time correlation strategy, calibrated confidence, and a separately reviewed promotion process.

## 12. Future Work

- Collect independently labelled telemetry from a realistic testbed or authorised operational environment.
- Validate models against fault patterns not used by the simulator's generator.
- Add a general event-time windowing/join mechanism with late-arrival handling and bounded state.
- Calibrate classifier probabilities and define abstention thresholds.
- Evaluate latency under sustained, multi-process and multi-host load.
- Use a shared rate limiter and production authentication gateway for deployment beyond local development.
- Establish formal model governance: candidate registry, signed artifacts, validation gates, rollback and human approval.

## References

[1] OpenTelemetry, “Documentation,” OpenTelemetry project. https://opentelemetry.io/docs/ (accessed Dec. 26, 2026).

[2] Prometheus Authors, “Overview,” Prometheus documentation. https://prometheus.io/docs/introduction/overview/ (accessed Dec. 26, 2026).

[3] Jaeger Authors, “Architecture,” Jaeger documentation. https://www.jaegertracing.io/docs/2.23/architecture/ (accessed Dec. 26, 2026).

[4] L. Breiman, “Random Forests,” *Machine Learning*, vol. 45, pp. 5–32, 2001. doi: 10.1023/A:1010933404324.

[5] F. T. Liu, K. M. Ting, and Z.-H. Zhou, “Isolation Forest,” in *Proc. 8th IEEE Int. Conf. on Data Mining*, 2008, pp. 413–422. doi: 10.1109/ICDM.2008.17.

[6] scikit-learn Developers, “RandomForestClassifier,” scikit-learn 1.9.1 documentation. https://scikit-learn.org/1.9.1/modules/generated/sklearn.ensemble.RandomForestClassifier.html (accessed Dec. 26, 2026).

[7] scikit-learn Developers, “IsolationForest,” scikit-learn 1.9.1 documentation. https://scikit-learn.org/1.9.1/modules/generated/sklearn.ensemble.IsolationForest.html (accessed Dec. 26, 2026).

## Appendix A — Local service endpoints

| Component | Local endpoint |
|---|---|
| React/Vite dashboard | http://localhost:5173/ |
| FastAPI backend | http://localhost:8000/ |
| FastAPI health | http://localhost:8000/health |
| Swagger API docs | http://localhost:8000/docs |
| Prometheus | http://localhost:9090/ |
| Jaeger UI | http://localhost:16686/ |
| OpenTelemetry OTLP gRPC | localhost:4317 |
| OpenTelemetry OTLP HTTP | localhost:4318 |
| Auth service | http://localhost:8001/ |
| Payment service | http://localhost:8002/ |
| Database service | http://localhost:8003/ |
| Order service | http://localhost:8004/ |

## Appendix B — Key snapshot-shadow endpoints

- `GET /api/v1/shadow/snapshots/status`
- `POST /api/v1/shadow/snapshots`
- `GET /api/v1/shadow/snapshots/stats`
- `GET /api/v1/shadow/snapshots/results`
- `GET /api/v1/shadow/snapshots/monitor/status`
- `GET /api/v1/shadow/snapshots/monitor/stats`
- `GET /api/v1/shadow/snapshots/monitor/alerts`
- `GET /api/v1/shadow/snapshots/monitor/episodes/stats`
- `GET /api/v1/shadow/snapshots/monitor/episodes`

## Appendix C — Institutional details to complete

Complete the student name, institution, guide, academic year, programme nomenclature, certificate/declaration text, and any institution-specific formatting before formal submission. The current document is a source-grounded project report draft, not an institution-certified final copy.
