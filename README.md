# AI-Radar-Jedha

An intelligent monitoring app for AI news (Jedha Full Stack final project).

- Automatic daily collection of AI papers (arXiv, Hugging Face)
- Topic classification with links to the original sources
- Personalized news feed based on the user's interests
- Chat to ask questions across the whole article corpus (RAG)

## Tech stack

- **Python**: collection, cleaning, embeddings (`sentence-transformers`)
- **PostgreSQL** on Neon + **pgvector**: articles and vectors
- **Airflow** + **Docker**: daily pipeline
- **FastAPI**: API
- **Streamlit**: front

## Project structure

```
api/          FastAPI (/health, /feed)
app/          Streamlit front and user accounts
core/         Database connection
dags/         Airflow DAGs (one per source)
db/           Database schema
ingestion/    Collectors (arXiv, Hugging Face)
processing/   Cleaning, topics, embeddings
rag/          Search and context for the chat
tests/        Tests (pytest)
```

## Quick start

1er terminal: .venv\Scripts\python -m uvicorn api.main:app --port 8000
2eme terminal: .venv\Scripts\python -m streamlit run app/streamlit_app.py