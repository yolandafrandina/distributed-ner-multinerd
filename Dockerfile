FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.27 /uv /uvx /bin/

# Interprete di sistema dell'immagine: uv non scarica altri Python.
# PYTHONHASHSEED, PYTHONUNBUFFERED: output e hash riproducibili.
# HF_HOME: cartella della cache Hugging Face, montata come volume.
ENV UV_PYTHON_DOWNLOADS=never \
    PYTHONHASHSEED=0 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-cache

COPY main.py ./
COPY src/ src/
