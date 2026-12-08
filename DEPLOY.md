# Deploying DocuMind AI (Universal Document RAG Assistant)

DocuMind AI wraps the existing hybrid RAG pipeline (`src/`) in a single **FastAPI** server (`api.py`) that serves both the REST API and the modern web UI (`static/`).

---

## 1. Environment Variables

Create a `.env` file in the project root (for local runs) or configure environment variables in your cloud provider dashboard:

```env
COHERE_API_KEY=your_cohere_api_key_here
```

> **Note:** `src/model_configs.py` requires `COHERE_API_KEY` at startup. Make sure it is set before starting the server.

---

## 2. Run Locally

### Using `uv` / existing `.venv`

```bash
# Activate virtual environment
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# Install any newly added dependencies
pip install -r requirements.txt
# (or with uv: uv pip install fastapi uvicorn python-multipart)

# Start the FastAPI server with hot reload
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Open your browser at:
- **Web Interface:** `http://localhost:8000`
- **API Docs (Swagger):** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/api/health`

---

## 3. Run with Docker

```bash
# Build the image
docker build -t nyaya-ai-legal-assistant .

# Run the container (passing COHERE_API_KEY from .env or directly)
docker run --rm -p 8000:8000 --env-file .env nyaya-ai-legal-assistant
```

To persist uploaded PDFs and rebuilt FAISS indices across container restarts, mount `./data`:

```bash
docker run --rm -p 8000:8000 --env-file .env -v "$(pwd)/data:/app/data" nyaya-ai-legal-assistant
```

---

## 4. Cloud Deployment Guides

### Option A: Render (Docker or Python Web Service)
1. Push your repository to GitHub (ensure `.env` is **not** committed).
2. In Render, click **New + -> Web Service** and connect your repository.
3. Choose **Runtime: Docker** (recommended) or **Python 3**:
   - If using **Python 3**:
     - **Build Command:** `pip install -r requirements.txt`
     - **Start Command:** `uvicorn api:app --host 0.0.0.0 --port $PORT`
   - If using **Docker**: Render automatically uses the `Dockerfile` and binds to `$PORT`.
4. Add `COHERE_API_KEY` under **Environment -> Environment Variables**.
5. Set **Health Check Path** to `/api/health`.
6. *(Optional)* Attach a Render Persistent Disk mounted at `/app/data` if you want uploaded PDFs to survive redeploys.

### Option B: Railway
1. Create a new project on [Railway](https://railway.app/) from your GitHub repo.
2. Railway automatically detects the `Dockerfile` (or Python project).
3. Add `COHERE_API_KEY` in the service **Variables** tab.
4. Railway injects `$PORT` automatically, which the `Dockerfile` `CMD` binds to (`0.0.0.0:${PORT:-8000}`).
5. *(Optional)* Add a Railway Volume mounted at `/app/data` to persist uploaded PDFs.

### Option C: Hugging Face Spaces (Docker)
1. Create a new Space on Hugging Face and select **SDK: Docker (Blank)**.
2. Push this repository to the Space repo.
3. In the Space's `README.md` YAML frontmatter, set `app_port: 7860` (Hugging Face Spaces routes traffic to port `7860` by default) and add a Space variable `PORT=7860` in **Settings -> Variables and secrets**.
4. Add `COHERE_API_KEY` as a **Secret** in **Settings -> Variables and secrets**.
5. Wait for the Docker build to finish — the NyayaAI UI will load directly inside the Space.

---

## 5. REST API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the DocuMind AI web UI (`static/index.html`) |
| `GET` | `/api/health` | Health status, indexed document/chunk count, supported formats, and Cohere key check |
| `GET` | `/api/documents` | Lists all indexed documents (`.pdf`, `.txt`, `.md`, `.docx`) in `data/raw` |
| `POST` | `/api/upload` | Uploads a supported file to `data/raw` and rebuilds the FAISS + BM25 index |
| `DELETE` | `/api/documents/{filename}` | Deletes a document from `data/raw` and rebuilds the FAISS + BM25 index |
| `POST` | `/api/chat` | Runs complexity routing + Hybrid RAG and returns answer, citations, and subqueries |
