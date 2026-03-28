# syntax=docker/dockerfile:1

# ---- build stage: install the package and its dependencies into a virtualenv ----------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install ".[api,ui]"

# ---- runtime stage ------------------------------------------------------------------
FROM python:3.12-slim

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HYBRID_RECSYS_DATA_DIR=/app/data \
    HYBRID_RECSYS_DB_PATH=/var/lib/hybrid-recsys/app.db \
    HYBRID_RECSYS_LOG_JSON=true

# Run as an unprivileged user. The database lives in its own directory so it can be a volume.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data /var/lib/hybrid-recsys \
    && chown -R appuser:appuser /app /var/lib/hybrid-recsys

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appuser data/samples ./data/samples
# The dashboard is started with `streamlit run`, which needs a script file.
COPY --chown=appuser:appuser src/hybrid_recsys/ui/dashboard/app.py ./dashboard_app.py

USER appuser
EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status == 200 else 1)"

# Default: the API. docker-compose overrides the command for the dashboard.
CMD ["uvicorn", "hybrid_recsys.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]