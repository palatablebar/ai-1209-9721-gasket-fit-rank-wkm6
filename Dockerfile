FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    GASKET_DB_PATH=/data/gasket_fit_rank.db

WORKDIR /app

COPY config/ /app/config/
COPY docs/ /app/docs/
COPY src/ /app/src/
COPY tests/ /app/tests/
COPY pyproject.toml README.md requirements.txt /app/

RUN mkdir -p /data

EXPOSE 8000

CMD ["python3", "-m", "gasket_fit_rank.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
