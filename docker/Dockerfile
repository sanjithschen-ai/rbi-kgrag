# syntax=docker/dockerfile:1
###############################################################################
# Builder stage — runs as root so spaCy model installs into site-packages
# (fix: previously the model download ran after `USER kgrag`, landing in a
# root-owned /usr/local that the runtime user could not read → blank-model
# fallback warnings and missed generic entities)
###############################################################################
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc g++ git curl && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .

# torch 2.7 + cu128: required for RTX 5050 (Blackwell, sm_120). torch<=2.3
# ships no CUDA 12.8 kernels → silent CPU fallback (~1.75 s/vector).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128 \
 && pip install --no-cache-dir -r requirements.txt \
 && python -m spacy download en_core_web_lg

###############################################################################
# Runtime stage
###############################################################################
FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr poppler-utils libpq5 curl \
    && rm -rf /var/lib/apt/lists/*

# Copy fully-populated site-packages (includes en_core_web_lg) from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

RUN useradd --create-home --shell /bin/bash kgrag \
 && mkdir -p /data/raw_pdfs && chown -R kgrag:kgrag /data

WORKDIR /srv/kgrag
COPY --chown=kgrag:kgrag . .

USER kgrag

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
