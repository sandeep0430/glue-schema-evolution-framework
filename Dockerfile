# Local demo image. Everything runs against DuckDB inside the container, so the image
# needs no cloud credentials and no network at run time.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    SCHEMA_GUARD_LOG_FORMAT=json

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY seeds/specs ./seeds/specs
COPY Makefile ./
COPY benchmark ./benchmark
COPY tests ./tests

# Writable locations for generated batches, the contract registry and the DuckDB file.
RUN mkdir -p seeds/batches contracts artifacts warehouse

ENTRYPOINT ["schema-guard"]
CMD ["--help"]
