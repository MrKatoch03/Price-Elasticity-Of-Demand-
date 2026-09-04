# Base Image
FROM python:3.11-slim

WORKDIR /app

ENV PROJECT_ROOT=/app
ENV ARTIFACTS_ROOT=/tmp/artifacts
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY utils/ ./utils/

RUN mkdir -p /app/logs
RUN adduser --disabled-password --gecos "" appuser
RUN chown -R appuser:appuser /app/logs
USER appuser

EXPOSE 6000

CMD ["gunicorn", "-k", "uvicorn.workers.UvicornWorker", "-w", "2", "-b", "0.0.0.0:6000", "--timeout", "180", "src.api:app"]



