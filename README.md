# WorkMind AI — FastAPI backend

This backend is structured to match the supplied WorkMind React frontend API. It keeps Ollama as the answer-generation provider and uses Docling for document ingestion.

## Document pipeline: Docling → JSON → human review → release → employee RAG

1. A team lead uploads a supported file to `POST /api/v1/documents/upload`.
2. `app/ai/extraction.py` runs Docling `DocumentConverter`, exports structured document data with `export_to_dict()` and a Markdown preview with `export_to_markdown()`.
3. The structured JSON is saved in the database with status `review`. It is returned as the frontend's `extracted` field; Markdown is returned as `markdown`.
4. The team lead edits and saves JSON with `PATCH /api/v1/documents/{id}`.
5. `POST /api/v1/documents/{id}/release` marks it released.
6. `POST /api/v1/chat/ask` searches only released documents, supplies relevant text to Ollama, and returns `{answer, sources}`.

The initial retrieval implementation is lightweight lexical matching, not a vector database. It is a functional baseline and can later be upgraded to embeddings/reranking without changing the frontend contract.

## Structure

```text
app/
  main.py
  api/v1/router.py
  core/{config,security,serializers}.py
  db/{session,models}.py
  ai/{extraction.py,providers/ollama.py}
  modules/
    auth/router.py
    documents/router.py
    chat/router.py
    admin_router.py
```

## Setup (Windows PowerShell)

```powershell
cd path\to\workmind-backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` before running. Set a long random `SECRET_KEY` and change the bootstrap admin password. Start Ollama separately and ensure the configured model is downloaded, for example `ollama pull qwen2.5:1.5b`.

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to inspect the API. The first startup creates the SQLite database and a bootstrap admin account from `.env`.

## Frontend configuration

In the React frontend `.env`:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1
VITE_DEMO_MODE=false
```

Restart Vite after changing `.env`.

## Frontend API contract

| Frontend call | Backend route | Role |
|---|---|---|
| Login | `POST /auth/login` | Public |
| Current user | `GET /auth/me` | Authenticated |
| List documents | `GET /documents` | Team lead / admin |
| Upload + Docling extraction | `POST /documents/upload` (multipart `file`, `category`) | Team lead / admin |
| Save reviewed JSON | `PATCH /documents/{id}` (`{ "extracted": {} }`) | Team lead / admin |
| Release | `POST /documents/{id}/release` | Team lead / admin |
| Delete document | `DELETE /documents/{id}` | Team lead / admin |
| Ask WorkMind | `POST /chat/ask` (`{ "message": "..." }`) | Authenticated |
| List users | `GET /admin/users` | Admin |
| Create user | `POST /admin/users` | Admin |
| Edit user | `PATCH /admin/users/{id}` | Admin |
| Delete user | `DELETE /admin/users/{id}` | Admin |

## Important production work still required

- Configure HTTPS, a production database (PostgreSQL recommended), backups and persistent private file storage.
- Replace the development bootstrap credentials and secret; do not commit `.env` or uploaded documents.
- Add audit logs, password reset/invitation flow, rate limits and stricter file scanning/validation.
- Consider asynchronous background extraction for large files and extraction job status polling.
- Replace lexical retrieval with embeddings/vector search and robust chunk-level citations when the knowledge base grows.
- Review data retention and access policies before production deployment.

This implementation uses bearer JWTs because that is what the supplied frontend API adapter sends. The frontend's localStorage token storage is convenient for a prototype; consider an HttpOnly secure cookie approach for production.
