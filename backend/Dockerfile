FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install the same backend, observability, and ML dependencies used by the project.
# The phase1c -> phase1b -> backend requirements chain is preserved.
COPY backend/requirements.txt /app/backend/requirements.txt
COPY requirements-phase1b.txt requirements-phase1c.txt /app/
RUN pip install --no-cache-dir -r /app/requirements-phase1c.txt

# Application source and trained inference artifacts.
COPY backend /app/backend
COPY simulator /app/simulator
COPY ml_engine /app/ml_engine
COPY models /app/models
# Task 60 event-level shadow models
COPY reports/task60/candidates/task60_event_classifier_candidate.joblib /app/reports/task60/candidates/
COPY reports/task60/candidates/task60_anomaly_detector_candidate.joblib /app/reports/task60/candidates/

# Task 69 cross-service snapshot candidate
COPY reports/task69/candidates/task69_resilient_cross_service_classifier_candidate.joblib /app/reports/task69/candidates/

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
