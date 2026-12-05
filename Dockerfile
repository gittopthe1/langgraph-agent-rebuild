FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AGENT_HOME=/app

WORKDIR /app

COPY pyproject.toml README.md ./
COPY agent_system ./agent_system
COPY data ./data

RUN pip install --no-cache-dir .

# 以非 root 运行；SQLite 需要写 data/ 目录
RUN useradd --create-home --uid 10001 app && chown -R app:app /app
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["uvicorn", "agent_system.api:app", "--host", "0.0.0.0", "--port", "8000"]
