FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    PYTHONHASHSEED=0

RUN pip install --no-cache-dir "numpy>=1.26,<3.0" "scipy>=1.11,<2.0"

WORKDIR /app
COPY baseline.py /app/baseline.py
COPY baseline.py /app/solution.py
COPY public_cases.py /app/public_cases.py
