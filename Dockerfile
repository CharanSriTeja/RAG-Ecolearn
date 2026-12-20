FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface \
    RAG_PORT=8000

WORKDIR /app

# Install minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep the Docker image small and fast on EC2
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3.0"

# Install remaining runtime dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy runtime application code and pre-built indexes
COPY server.py retrieve.py generation.py ./
COPY agent ./agent
COPY database ./database
COPY chroma_db ./chroma_db
COPY processed ./processed

EXPOSE 8000

CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-${RAG_PORT:-8000}}"]
