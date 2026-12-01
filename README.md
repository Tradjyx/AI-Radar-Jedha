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
eval/         Offline evaluation of the chat (MLflow)
tests/        Tests (pytest)
```

## Quick start

1er terminal: .venv\Scripts\python -m uvicorn api.main:app --port 8000
2eme terminal: .venv\Scripts\python -m streamlit run app/streamlit_app.py

## Evaluate the chat

`eval/` measures the chat on a fixed set of 50 questions (`eval/golden_dataset.json`): 36 on topics covered by the radar, each with the ids of the articles that answer it, 7 off-topic questions that must get no source, and 7 AI questions the radar does not cover. The search only looks at articles up to the `max_article_id` of the set, so a run can be replayed and compared with the previous ones even when new articles arrive. Choices behind it: `docs/decisions/` (DEC-01, DEC-02).

```bash
pip install -r requirements-dev.txt                                  # includes mlflow
python -m eval.run --retrieval-only                                  # search metrics only, free
python -m eval.run                                                   # search + answers (about $0.005 of LLM calls)
python -m eval.run --min-similarity 0.5 --run-name threshold-0.50    # try another setting
python -m eval.run --ui                                              # compare the runs on http://localhost:8920
```

`--limit` and `--min-similarity` default to the settings of the chat (`rag/answer.py`). The script uses the code of the chat as it is, it never changes it.

For now the search metrics use the question as written, while the chat first translates it into English (`rag/translate.py`): the next version of the set will align the two.

Each run is stored in MLflow: settings and averages in the `mlflow` schema of the Neon database (built from `DATABASE_URL`, no new variable), the question-by-question table in `data/mlflow/artifacts/` on the machine that ran it (not versioned).

One-time setup, already done on the team database: `CREATE SCHEMA mlflow;`. On a new database, run it first; the first `python -m eval.run` then creates the MLflow tables in that schema (about 8 minutes on Neon, then a few seconds per run). Everything MLflow stores can be removed with `DROP SCHEMA mlflow CASCADE;`, without touching the tables of the app.

| Metric | Meaning |
|---|---|
| `hit_rate`, `mrr` | on-topic questions: an expected article is among the sources found, and how high (1 / rank of the first one) |
| `blocked_rate` | off-topic questions: no source passes the threshold |
| `limite_sources` | uncovered AI questions: average number of sources found (for information) |
| `expected_cited_rate` | on-topic questions: the answer cites an expected article |
| `valid_citations_rate` | every [n] in the answer points to a source given to the LLM |
| `short_rate` | the answer has 100 words or fewer |
| `no_source_rate` | off-topic questions: the fixed answer "Le radar n'a pas d'article sur ce sujet." |
| `total_cost`, `mean_seconds` | cost of the LLM calls in $, average time of an answer |
