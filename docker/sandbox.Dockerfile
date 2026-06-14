FROM python:3.11-slim

RUN pip install --no-cache-dir pytest==8.3.5 \
    && useradd --create-home --uid 10001 runner

USER runner
WORKDIR /workspace

ENTRYPOINT []

