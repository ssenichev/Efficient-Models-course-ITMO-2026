# Linux CPU baseline only. MPS and iOS builds run natively on macOS.
FROM python:3.11.14-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY src ./src
RUN uv sync --frozen --extra model
COPY data ./data
ENTRYPOINT ["uv", "run", "--frozen", "--extra", "model", "efficient-tts"]
