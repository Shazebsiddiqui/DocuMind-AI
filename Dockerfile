FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    NLTK_DATA=/app/.cache/nltk_data \
    PORT=8000

WORKDIR /app

# System dependencies required by PyPDF / FAISS / Sentence-Transformers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Pre-download NLTK tokenizer data
RUN python -c "import nltk; nltk.download('punkt_tab', download_dir='/app/.cache/nltk_data')"

# Copy application source, prompts, data, and frontend static assets
COPY api.py app.py ./
COPY src/ ./src/
COPY prompts/ ./prompts/
COPY static/ ./static/
COPY data/ ./data/

# Ensure writable directories for PDF uploads, FAISS vector rebuilds, and model caches
RUN mkdir -p /app/data/raw /app/data/vectors /app/.cache/huggingface /app/.cache/nltk_data \
    && chmod -R 777 /app/data /app/.cache

EXPOSE 7860

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-7860}"]
