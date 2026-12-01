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

`eval/` measures the chat on a fixed set of 62 questions (`eval/golden_dataset.json`, version 2): 36 on topics covered by the radar, each with the ids of the articles that answer it, 7 off-topic questions that must get no source, 7 AI questions the radar does not cover, and 12 questions about a period ("la semaine dernière", "il y a 3 semaines", "en octobre"…). The search only looks at articles up to the `max_article_id` of the set, so a run can be replayed and compared with the previous ones even when new articles arrive. Choices behind it: `docs/decisions/` (DEC-01, DEC-02, DEC-04).

```bash
pip install -r requirements-dev.txt                                  # includes mlflow
python -m eval.run --retrieval-only                                  # search metrics only, free
python -m eval.run                                                   # search + answers (about $0.005 of LLM calls)
python -m eval.run --min-similarity 0.5 --run-name threshold-0.50    # try another setting
python -m eval.run --ui                                              # compare the runs on http://localhost:8920
```

`--limit` and `--min-similarity` default to the settings of the chat (`rag/answer.py`). The script uses the code of the chat as it is, it never changes it.

Two things are frozen in the set so that runs can be replayed:
- **The date.** Periods are counted from the `reference_date` of the set (2026-11-25, the day after the last article of the corpus), not from today: the script passes it to the chat as `now`.
- **The translation.** The chat translates the question into English before searching (`rag/translate.py`), and two translations of the same question often differ. Each question carries its English search text, `search_en`, made once as the chat does it, `to_english(remove_period(question))`, and proofread. `--retrieval-only` searches with it, so it is free and gives the same result every time. A full run goes through `answer()` and translates live, like the chat. The run records `translation_prompt_sha256`: when the translation prompt changes, or the period patterns of `rag/period.py`, the `search_en` texts are out of date.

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
| `period_detected_rate` | period questions: the period found in the question (`rag/period.py`) is the expected one, including "no period" |
| `period_hit_rate` | period questions with expected articles: one of them is among the sources found |
| `period_blocked_rate` | period questions on a topic absent from the period: no source found |

Each run also lists the set as a dataset (`golden-v2` in the Datasets column of MLflow) and attaches the file, along with the text of the two prompts it used (`answer_prompt.txt`, `translation_prompt.txt`). Between version 1 and version 2, `hit_rate`, `mrr`, `blocked_rate`, `limite_sources`, `expected_cited_rate` and `no_source_rate` cover the same 50 questions with the same cutoff, but version 1 searched with the question in French while version 2 searches in English, like the chat: the gap between a v1 run and a v2 run on these metrics is the effect of the translation, not of a setting. To compare settings, compare runs of the same version. `valid_citations_rate`, `short_rate`, `mean_seconds` and `total_cost` cover every question, period questions included, so they do not compare across versions at all.
