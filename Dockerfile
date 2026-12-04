# Pin Python base image for deterministic reproducible builds
FROM python:3.13.4-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app

# Install strictly pinned dependencies first for optimal Docker layer caching
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir --require-hashes=false -r requirements.txt

# Copy source, tests, and documentation
COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md Makefile ./

# Install package in non-editable mode without fetching unpinned deps
RUN pip install --no-cache-dir --no-deps .

# Default one-command end-to-end execution (tests + sample evaluation + benchmarks + report)
CMD ["python", "-m", "bond_engine.cli", "run-all"]
