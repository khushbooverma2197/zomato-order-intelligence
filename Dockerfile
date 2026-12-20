FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# dependencies first so this layer is cached when only code changes; CPU-only torch keeps the image small.
# Optional secret `corp_ca` (PEM) is trusted only during this pip step for TLS-inspecting proxies; it is not stored in the image.
# Long timeout + build-cache mount: inspecting proxies can stall large wheels, and finished downloads survive a retry.
COPY requirements.txt .
RUN --mount=type=secret,id=corp_ca,required=false \
    --mount=type=cache,target=/root/.cache/pip \
    BUNDLE=/etc/ssl/certs/ca-certificates.crt; \
    if [ -s /run/secrets/corp_ca ]; then cat "$BUNDLE" /run/secrets/corp_ca > /tmp/ca-bundle.pem; BUNDLE=/tmp/ca-bundle.pem; fi; \
    PIP_CERT="$BUNDLE" pip install --timeout 600 --retries 10 \
        --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt \
    && rm -f /tmp/ca-bundle.pem

COPY src/ src/
COPY app/ app/
COPY guardrails/ guardrails/
COPY mlops/ mlops/
COPY prompts/ prompts/
COPY models/ models/
COPY data/ data/
COPY scripts/partD_build_index.py scripts/partD_build_index.py

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
