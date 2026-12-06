# syntax=docker/dockerfile:1
# Build context = REPO ROOT.  docker build -f services/xray/Dockerfile .
ARG BASE_IMAGE=pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
FROM ${BASE_IMAGE}

ARG TORCH_INDEX_URL=""

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    PYTHONPATH=/app
WORKDIR /app

# system packages for this service only (libreoffice + Arabic font: PDF export of the report, see report_export/)
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
        libreoffice-writer fontconfig fonts-hosny-amiri \
    && rm -rf /var/lib/apt/lists/*

# 1) third-party requirements first (heavy, changes rarely -> cached layer).
#    The constraints file freezes torch/torchvision/torchaudio if the base image
#    already ships them, so pip fails loudly instead of silently replacing torch.
COPY services/xray/requirements.txt .
RUN if [ -n "$TORCH_INDEX_URL" ]; then \
      pip install --index-url "$TORCH_INDEX_URL" torch==2.4.0 torchvision==0.19.0; \
    fi \
    && pip freeze | grep -iE '^(torch|torchvision|torchaudio)==' > /tmp/constraints.txt || true
RUN pip install -r requirements.txt -c /tmp/constraints.txt

# 2) shared schemas (changes often, so it comes after requirements)
COPY schemas /schemas
RUN pip install /schemas

# 3) service code and tests
COPY services/xray/src /app/src
COPY services/xray/ml /app/ml
COPY services/xray/report_export /app/report_export
COPY services/xray/tests /app/tests

# non-root user; /models is pre-created so the named volume inherits its ownership
RUN mkdir -p /models \
    && useradd -m -u 1000 app \
    && chown -R app:app /app /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
