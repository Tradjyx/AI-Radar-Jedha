# AI-Radar-Jedha

An intelligent monitoring app for AI news.

Automatic collection of AI-related articles
Topic classification and summaries with links to the original sources
Chat to ask questions across the whole article corpus
Personalized news feed based on the user's interests

Full Stack final project, Jedha. Stack, setup instructions and screenshots to be added as the project progresses.

## Run locally

From the root of the project (branch `dev`), with Python 3.11 or later:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-api.txt
cp .env.exemple .env               # then fill in the values (ask the team)
```

Variables used by the API and the front, in `.env`:

| Variable | Used for |
|---|---|
| `DATABASE_URL` | the shared PostgreSQL database (Neon) |
| `OPENROUTER_API_KEY` | the answers of the chat (LLM called through OpenRouter) |
| `API_URL` | the address of the API, read by the front (default `http://localhost:8000`) |

Start the API, then the front, in two terminals:

```bash
uvicorn api.main:app --reload            # API on http://localhost:8000
streamlit run app/streamlit_app.py       # front on http://localhost:8501
```

Sign in (or create an account), then ask a question in the right-hand panel, "Demander au radar".
The first question takes about 15 seconds: the API loads the embedding model once, then answers in a few seconds.
The chat can also be tried without the front:

```bash
python -m rag.answer "Comment donner une mémoire à long terme à un agent ?"
```

Tests run offline: `pip install -r requirements-dev.txt`, then `python -m pytest -q`.

## Evaluate the chat

`eval/` measures the chat on a fixed set of 50 questions (`eval/golden_dataset.json`): 36 on topics covered by the radar, each with the ids of the articles that answer it, 7 off-topic questions that must get no source, and 7 AI questions the radar does not cover. The search only looks at articles up to the `max_article_id` of the set, so a run can be replayed and compared with the previous ones even when new articles arrive. Choices behind it: `docs/decisions/` (DEC-01, DEC-02).

```bash
pip install -r requirements-dev.txt                    # includes mlflow
python -m eval.run --retrieval-only                    # search metrics only, free
python -m eval.run                                     # search + answers (about $0.005 of LLM calls)
python -m eval.run --min-similarity 0.5 --run-name threshold-0.50   # try another setting
python -m eval.run --ui                                # compare the runs on http://localhost:8920
```

`--limit` and `--min-similarity` default to the settings of the chat (`rag/answer.py`). The script uses the code of the chat as it is, it never changes it.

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
