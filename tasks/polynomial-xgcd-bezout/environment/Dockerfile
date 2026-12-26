FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    PYTHONHASHSEED=0

RUN apt-get update && apt-get install -y --no-install-recommends g++ clang && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir "numpy>=1.26,<3.0" "scipy>=1.11,<2.0"

WORKDIR /app
COPY baseline.cpp /app/baseline.cpp
COPY baseline.cpp /app/solution.cpp
COPY public_cases.py /app/public_cases.py
