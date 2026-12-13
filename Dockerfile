FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000 MINILM_DIR=/opt/minilm OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
COPY fetch_minilm.py requirements-render.txt ./
RUN python fetch_minilm.py && pip install --no-cache-dir -r requirements-render.txt
COPY . .
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 CMD python -c "import urllib.request, os; urllib.request.urlopen('http://localhost:'+os.environ['PORT']+'/health', timeout=4)"
CMD ["sh","-c","exec uvicorn backend.main:app --workers 1 --host 0.0.0.0 --port $PORT"]
