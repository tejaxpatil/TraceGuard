# TraceGuard

<p align="center">

**AI-Powered AIOps & Observability Platform**

Detect abnormal system behaviour, investigate service degradation, and explore cross-service failure patterns using machine learning and telemetry intelligence.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Cloudflare%20Pages-00C7B7?style=for-the-badge&logo=cloudflare)](https://traceguard-007.pages.dev/)
[![Backend](https://img.shields.io/badge/Backend-Render-46E3B7?style=for-the-badge&logo=render)](https://traceguard-wjg3.onrender.com/health)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![React](https://img.shields.io/badge/React-TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)

</p>

---

## Overview

Modern distributed applications generate large volumes of telemetry across interconnected services. Identifying abnormal behaviour, understanding service dependencies, and correlating failures across multiple components can be challenging.

**TraceGuard** is an AI-powered observability and AIOps platform designed to address this problem.

It combines telemetry ingestion, machine-learning-based anomaly detection, scenario classification, shadow model evaluation, and cross-service incident intelligence in a unified dashboard.

The platform includes a simulated microservice environment that generates realistic telemetry and failure scenarios, allowing the complete monitoring and analysis workflow to be demonstrated without connecting to a real production system.

> **Project scope:** TraceGuard is a research and demonstration platform. Its datasets and scenario labels are generated using a simulator. Model outputs and evaluation results should be interpreted as experiments on synthetic data, not as evidence of production accuracy.

## Live Demo

**Explore TraceGuard:** https://traceguard-007.pages.dev/

The hosted demonstration includes:

- System overview and telemetry monitoring.
- ML-based anomaly detection and scenario predictions.
- Shadow model monitoring and candidate comparisons.
- Cross-service snapshot intelligence.
- Correlated findings and incident-monitoring workflows.
- Synthetic demonstration data for exploring the dashboard.

The hosted demo uses read-only access to protect shared demonstration state.

**Note:** The hosted environment uses a free-tier backend. Initial requests may take longer if the service has been idle. Prometheus traffic charts are disabled in the hosted demonstration; the full observability stack is available in the local environment.

## Key Features

### 1. Telemetry Ingestion & Monitoring

- Ingest individual and batch telemetry events.
- Monitor CPU utilization, memory consumption, latency, error rate, and request rate.
- Track telemetry across multiple services.
- Store and retrieve telemetry through the FastAPI backend.

### 2. Machine Learning Intelligence

- **Random Forest:** Predicts predefined system failure and degradation scenarios.
- **Isolation Forest:** Identifies anomalous telemetry patterns.
- Feature preprocessing and model inference through a dedicated ML pipeline.
- Classification confidence and anomaly indicators displayed in the dashboard.

### 3. Shadow Model Evaluation

Evaluate candidate models alongside the primary inference pipeline without changing its decisions.

- Event-level shadow inference.
- Candidate prediction comparisons.
- Model readiness and execution monitoring.
- Shadow inference results and disagreement tracking.

### 4. Cross-Service Snapshot Intelligence

TraceGuard goes beyond isolated telemetry events by analyzing bounded snapshots of multiple services.

The Task 69 cross-service candidate pipeline:

1. Accepts a snapshot containing telemetry from multiple services.
2. Validates service coverage and timestamp alignment.
3. Generates a canonical payload fingerprint for idempotency.
4. Engineers cross-service features.
5. Runs candidate scenario classification.
6. Records shadow findings.
7. Groups related findings into correlated episodes.

The snapshot pipeline supports 3-of-4 or 4-of-4 service coverage and enforces a maximum timestamp span of 1.25 seconds.

Snapshot retries with the same ID and payload return the stored result. Reusing an ID with a different payload is rejected.

**Important:** Cross-service candidate predictions remain isolated from primary inference decisions. They are monitoring signals, not confirmed root causes or production incidents.

### 5. Alert & Incident Workflows

- Configurable alert rules.
- Alert event history.
- Incident correlation and lifecycle management.
- Grouping related findings into episodes.
- Noise-reduction monitoring.
- Notification management.

### 6. Observability Integration

Integrates established observability tools for distributed system monitoring:

- **OpenTelemetry:** Telemetry instrumentation and collection.
- **Prometheus:** Metrics collection and querying.
- **Jaeger:** Distributed trace exploration.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Frontend["Frontend"]
        UI["React + TypeScript Dashboard"]
    end

    subgraph Hosted["Hosted Deployment"]
        CF["Cloudflare Pages"]
        RENDER["Render - FastAPI Backend"]
        DB[("SQLite")]
    end

    subgraph Services["Simulated Microservices"]
        AUTH["Auth Service"]
        ORDER["Order Service"]
        PAYMENT["Payment Service"]
        DATABASE["Database Service"]
    end

    subgraph Intelligence["ML Intelligence Engine"]
        INGEST["Telemetry Ingestion"]
        PRIMARY["Primary Inference"]
        ANOMALY["Isolation Forest"]
        CLASSIFIER["Random Forest"]
        SHADOW["Shadow Model Evaluation"]
        SNAPSHOT["Cross-Service Snapshot Pipeline"]
        CORRELATION["Finding Correlation"]
    end

    subgraph Observability["Local Observability Stack"]
        OTEL["OpenTelemetry Collector"]
        PROM["Prometheus"]
        JAEGER["Jaeger"]
    end

    CF --> UI
    UI <-->|REST API| RENDER
    RENDER --> DB
    RENDER --> INGEST

    AUTH --> INGEST
    ORDER --> INGEST
    PAYMENT --> INGEST
    DATABASE --> INGEST

    INGEST --> PRIMARY
    PRIMARY --> ANOMALY
    PRIMARY --> CLASSIFIER

    INGEST --> SHADOW
    INGEST --> SNAPSHOT
    SNAPSHOT --> CORRELATION
    SHADOW --> DB
    CORRELATION --> DB
    PRIMARY --> DB

    AUTH -.-> OTEL
    ORDER -.-> OTEL
    PAYMENT -.-> OTEL
    DATABASE -.-> OTEL

    OTEL --> JAEGER
    AUTH -. metrics .-> PROM
    ORDER -. metrics .-> PROM
    PAYMENT -. metrics .-> PROM
    DATABASE -. metrics .-> PROM
```

The hosted architecture serves the dashboard and API. The simulated microservices and full Prometheus/Jaeger observability environment are available in the local demonstration setup.

## Telemetry-to-Intelligence Workflow

```mermaid
flowchart TD
    A["Microservice Telemetry"] --> B["Telemetry Ingestion API"]
    B --> C["Validation & Preprocessing"]
    C --> D["Primary ML Inference"]

    D --> E["Random Forest Classification"]
    D --> F["Isolation Forest Anomaly Detection"]

    E --> G["Assessment Results"]
    F --> G

    C --> H["Shadow Evaluation"]
    H --> I["Candidate Model Comparison"]

    C --> J["Cross-Service Snapshot"]
    J --> K["Coverage & Timestamp Validation"]
    K --> L["Cross-Service Feature Engineering"]
    L --> M["Task 69 Candidate Classifier"]
    M --> N["Shadow Findings"]
    N --> O["Correlated Episodes"]

    G --> P[("SQLite Storage")]
    I --> P
    O --> P

    P --> Q["React Monitoring Dashboard"]
```

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite, Tailwind CSS |
| Backend | Python, FastAPI, Pydantic, Uvicorn |
| Machine Learning | Scikit-learn, NumPy, Pandas, SciPy |
| Model Persistence | Joblib |
| Database | SQLite |
| Observability | OpenTelemetry, Prometheus, Jaeger |
| Containerization | Docker, Docker Compose |
| Testing | Pytest, TypeScript, Vite |
| Frontend Hosting | Cloudflare Pages |
| Backend Hosting | Render |
| Version Control | Git, GitHub |

---

## Repository Structure

```text
TraceGuard/
│
├── backend/
│   └── app/                  # FastAPI application, APIs and security
│
├── frontend/                 # React + TypeScript dashboard
│
├── ml_engine/                # ML preprocessing, inference and evaluation
│
├── models/                   # Primary model artifacts
│
├── reports/                  # Candidate models and experiment reports
│
├── services/                 # Simulated microservices
│
├── simulator/                # Synthetic telemetry generation
│
├── data/                     # Telemetry datasets and local data
│
├── infrastructure/           # Observability Docker Compose setup
│
├── tests/                    # Automated backend and pipeline tests
│
├── docs/                     # Architecture and demo documentation
│
├── deliverables/             # Project report, paper and presentation
│
├── scripts/                  # Validation and utility scripts
│
├── docker-compose.yml
├── TESTING.md
└── README.md
```

## Running Locally

The local setup provides the complete TraceGuard environment, including the backend, frontend, simulated services, and observability tools.

### Prerequisites

- Python 3.12
- Node.js and npm
- Docker Desktop
- Git

### 1. Clone the repository

```bash
git clone https://github.com/tejaxpatil/TraceGuard.git
cd TraceGuard
```

Switch to the demonstration branch:

```bash
git checkout deployment-demo
```

### 2. Configure environment variables

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Review the configuration and update values where required.

Never commit real credentials or local `.env` files.

### 3. Start the observability stack

From the project root:

```powershell
docker compose -p observability -f .\infrastructure\observability\docker-compose.yml up -d
```

This starts the observability components.

### 4. Start the backend

```powershell
docker compose -f .\docker-compose.yml -f .\docker-compose.task72.override.yml -f .\docker-compose.task82.override.yml up -d traceguard-api
```

Verify the backend:

```powershell
Invoke-RestMethod http://localhost:8000/health
```

### 5. Start the frontend

Open another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open:

```text
http://localhost:5173
```

### 6. Access local observability tools

| Component | URL |
|---|---|
| TraceGuard Dashboard | http://localhost:5173 |
| FastAPI Health | http://localhost:8000/health |
| FastAPI API Documentation | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Jaeger | http://localhost:16686 |

For the complete local demonstration, see [`docs/DEMO_RUNBOOK.md`](docs/DEMO_RUNBOOK.md).

---

## API Overview

TraceGuard exposes REST endpoints through its FastAPI backend.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Backend and database health |
| `POST /api/v1/telemetry` | Ingest a telemetry event |
| `POST /api/v1/telemetry/batch` | Batch telemetry ingestion |
| `GET /api/v1/telemetry` | Retrieve telemetry |
| `GET /api/v1/intelligence/results` | Retrieve primary inference results |
| `GET /api/v1/intelligence/stats` | Intelligence statistics |
| `GET /api/v1/shadow/status` | Event-level shadow model status |
| `GET /api/v1/shadow/results` | Event-level shadow results |
| `/api/v1/shadow/snapshots` | Cross-service snapshot intelligence |
| `/api/v1/alerts/*` | Alert rules, events and incidents |
| `/api/v1/notifications/*` | Notification management |

For complete request and response schemas, use the FastAPI interactive documentation at `/docs` when running locally.

---

## Security & Engineering Decisions

TraceGuard includes several safeguards designed to protect the application and its demonstration environment:

- API request validation and bounded request sizes.
- Configurable rate limiting for protected snapshot operations.
- API-key authentication for protected snapshot endpoints.
- Configurable CORS origins.
- Security headers.
- Read-only hosted demonstration mode.
- Idempotent snapshot processing using snapshot IDs and payload fingerprints.
- Shadow candidate inference isolated from primary decisions.
- Environment-based configuration for credentials and deployment settings.

Secrets must remain server-side. Never expose backend API keys through frontend environment variables or commit them to Git.

---

## Testing & Validation

The project includes automated backend tests covering API behaviour, model workflows, security controls, telemetry processing, and cross-service snapshot operations.

Run the complete test suite:

```powershell
python -m pytest -q
```

Build the frontend:

```powershell
cd frontend
npm run build
```

**Latest recorded verification:**

| Check | Result |
|---|---|
| Backend test suite | 225 passed |
| Frontend TypeScript compilation | Passed |
| Vite production build | Passed |
| Demo read-only and security tests | 23 passed |

The frontend build reports a large JavaScript chunk advisory. It does not prevent a successful production build.

---

## Responsible Interpretation of ML Results

TraceGuard uses synthetic telemetry generated by its simulator.

A few important distinctions:

- Synthetic scenario performance does not establish real-world production accuracy.
- Classification confidence is a model score, not necessarily a calibrated probability.
- Agreement between candidate and primary models does not prove correctness.
- Shadow model findings are investigation signals, not confirmed incidents.
- The Task 69 cross-service classifier remains a candidate model and does not modify primary production decisions.
- Load and soak tests are bounded project experiments, not production capacity certifications.

These boundaries are intentional: the platform is designed to demonstrate an end-to-end AIOps workflow while keeping model evaluation separate from production decision-making.

---

## Documentation

| Document | Description |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Detailed architecture and data flow |
| [`docs/DEMO_RUNBOOK.md`](docs/DEMO_RUNBOOK.md) | Local startup and demonstration instructions |
| [`TESTING.md`](TESTING.md) | Test commands and validation guidance |
| `deliverables/` | Final report, research paper and presentation |
| `evidence/` | Selected machine-readable evaluation evidence |

---

## Future Scope

Potential areas for further development:

- Integration with real-world OpenTelemetry data sources.
- Advanced root-cause analysis across service dependencies.
- Time-series forecasting for proactive anomaly detection.
- Improved model explainability and drift monitoring.
- Distributed and persistent storage for larger deployments.
- More extensive validation against independently collected telemetry.

---

## Author

**Tejas Patil**

Information Science and Engineering

- GitHub: [@tejaxpatil](https://github.com/tejaxpatil)
- Project Repository: [TraceGuard](https://github.com/tejaxpatil/TraceGuard)
- Live Demonstration: [traceguard-007.pages.dev](https://traceguard-007.pages.dev/)

---

<p align="center">

**TraceGuard — Observe. Detect. Investigate.**

</p>
