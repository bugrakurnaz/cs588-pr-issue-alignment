FROM --platform=linux/amd64 python:3.8-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates ripgrep && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir pip==24.3.1 setuptools==69.5.1 wheel==0.45.1
COPY task-requirements.txt /opt/task-requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/task-requirements.txt
ENV PYTHONPATH=/workspace/src PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false USE_TORCH=0 USE_TF=0
COPY apply_patch.py /usr/local/bin/apply_patch
RUN chmod 755 /usr/local/bin/apply_patch
RUN useradd --create-home --uid 1000 agent && mkdir /workspace && chown agent:agent /workspace
USER agent
WORKDIR /workspace
