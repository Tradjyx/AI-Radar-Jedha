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
