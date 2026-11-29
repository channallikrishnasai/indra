# INDRA engine (serve.py): CPU-only PyTorch, offline inference. Weights are in the repo.
FROM python:3.12-slim

WORKDIR /app

# CPU wheels for torch keep the image small (no CUDA libraries)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy fastapi uvicorn

COPY serve.py ./
COPY indra_model ./indra_model
COPY weights ./weights

# hosts such as Render set PORT; default 8000 for local runs
CMD ["sh", "-c", "python serve.py --port ${PORT:-8000}"]
