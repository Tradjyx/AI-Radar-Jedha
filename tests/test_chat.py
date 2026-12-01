"""Tests hors ligne du chat (rag/answer.py, POST /chat, app/data.py) : ni réseau, ni Neon,
ni modèle d'embeddings. La recherche et le LLM sont remplacés par des fausses fonctions.
Lancement : python -m pytest tests/test_chat.py
"""
from datetime import UTC, datetime

import pytest
import requests
from fastapi.testclient import TestClient

from api import main
from app import data
from core import llm
from rag import answer as ra

ARTICLES = [
    {"id": 7, "title": "Leto", "abstract": "Abstract about agent memory.", "summary": "Fiche Leto.",
     "url": "https://example.org/7", "published_at": datetime(2026, 11, 20, tzinfo=UTC),
     "similarity": 0.6961},
    {"id": 9, "title": "MIRIX", "abstract": "Abstract about memory systems.", "summary": None,
     "url": "https://example.org/9", "published_at": datetime(2026, 11, 21, tzinfo=UTC),
     "similarity": 0.5941},
]


@pytest.fixture(autouse=True)
def no_translation(monkeypatch):
    """Dans ces tests, la traduction de la question est désactivée (pas d'appel LLM en plus)."""
    monkeypatch.setattr(ra, "to_english", lambda question: (question, 0.0))


def fake_llm(reply, calls):
    def ask(model, messages, max_tokens):
        calls.append(messages)
        return reply, 0.0001
    return ask


# --- rag/answer.py ---------------------------------------------------------------------------

def test_no_article_means_fixed_answer_without_llm(monkeypatch):
    calls = []
    monkeypatch.setattr(ra, "retrieve_articles", lambda q, limit, min_similarity, **filters: [])
    monkeypatch.setattr(ra.llm, "ask", fake_llm("ne doit pas servir", calls))
    assert ra.answer("Qui a gagné la Coupe du monde 2022 ?") == \
        {"answer": ra.NO_SOURCE, "sources": [], "other_sources": [], "cost": 0.0}
    assert calls == []


def test_llm_reads_abstracts_and_only_cited_sources_are_returned(monkeypatch):
    calls, asked = [], {}

    def retrieve(question, limit, min_similarity, days=None, min_days=None, max_id=None, now=None):
        asked.update(limit=limit, min_similarity=min_similarity, days=days, min_days=min_days,
                     max_id=max_id, now=now)
        return ARTICLES

    monkeypatch.setattr(ra, "retrieve_articles", retrieve)
    monkeypatch.setattr(ra.llm, "ask", fake_llm("Leto prédit l'utilité future [2].", calls))
    result = ra.answer("Mémoire d'agent ?")
    # pas de période dans la question ; ni coupure par id ni date figée hors de l'évaluation
    assert asked == {"limit": ra.LIMIT, "min_similarity": ra.MIN_SIMILARITY,
                     "days": None, "min_days": None, "max_id": None, "now": None}
    system, user = calls[0]
    assert system == {"role": "system", "content": ra.PROMPT}
    assert "Abstract about agent memory." in user["content"] and "Fiche Leto." not in user["content"]
    assert user["content"].endswith("Question : Mémoire d'agent ?")
    assert result["cost"] == 0.0001
    assert [(s["n"], s["id"], s["summary"], s["similarity"]) for s in result["sources"]] == \
        [(2, 9, None, 0.594)]
    # l'article trouvé mais pas cité est renvoyé à part, avec son numéro de source
    assert [(s["n"], s["id"], s["similarity"]) for s in result["other_sources"]] == [(1, 7, 0.696)]


def test_period_in_the_question_filters_the_search(monkeypatch):
    asked = {}

    def retrieve(question, limit, min_similarity, days=None, min_days=None, max_id=None, now=None):
        asked.update(question=question, days=days, min_days=min_days)
        return []

    monkeypatch.setattr(ra, "retrieve_articles", retrieve)
    result = ra.answer("Quoi de neuf sur les agents la semaine dernière ?")
    assert asked == {"question": "Quoi de neuf sur les agents?", "days": 14, "min_days": 7}
    assert result["answer"] == ra.NO_SOURCE_PERIOD


def test_search_uses_the_translation_but_the_llm_gets_the_original_question(monkeypatch):
    calls, asked = [], {}

    def retrieve(question, limit, min_similarity, days=None, min_days=None, max_id=None, now=None):
        asked["question"] = question
        return ARTICLES

    monkeypatch.setattr(ra, "retrieve_articles", retrieve)
    monkeypatch.setattr(ra, "to_english", lambda question: ("Agent memory?", 0.00002))
    monkeypatch.setattr(ra.llm, "ask", fake_llm("Leto [1].", calls))
    result = ra.answer("Mémoire d'agent ?")
    assert asked["question"] == "Agent memory?"
    assert calls[0][1]["content"].endswith("Question : Mémoire d'agent ?")
    assert result["cost"] == pytest.approx(0.00012)  # réponse + traduction


def test_cited_numbers():
    assert ra.cited_numbers("A [1]. B [2, 3]. C [1][4]. Pas une citation [x].") == {1, 2, 3, 4}
    assert ra.cited_numbers("D [5; 6]. E [7-9]. F [10–11].") == {5, 6, 7, 8, 9, 10, 11}


def test_empty_llm_answer_is_an_llm_error(monkeypatch):
    class Empty:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": None}}], "usage": {"cost": 0.0}}

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm.requests, "post", lambda url, **kwargs: Empty())
    with pytest.raises(llm.LLMError, match="vide"):
        llm.ask("model", [], max_tokens=10)


def test_llm_error_goes_up(monkeypatch):
    def broken(model, messages, max_tokens):
        raise llm.LLMError("OpenRouter ne répond pas après 3 essais")
    monkeypatch.setattr(ra, "retrieve_articles", lambda q, limit, min_similarity, **filters: ARTICLES)
    monkeypatch.setattr(ra.llm, "ask", broken)
    with pytest.raises(llm.LLMError):
        ra.answer("Mémoire d'agent ?")


# --- POST /chat ------------------------------------------------------------------------------

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    return TestClient(main.app)


def test_chat_returns_answer_sources_and_cost(client, monkeypatch):
    reply = {"answer": "Réponse [1].", "cost": 0.0001,
             "sources": [{"n": 1, **{k: ARTICLES[0][k] for k in ("id", "title", "url", "published_at",
                                                                   "summary", "abstract")}}]}
    monkeypatch.setattr(main, "answer", lambda question: reply)
    response = client.post("/chat", json={"question": "  Mémoire d'agent ?  "})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Réponse [1]." and body["cost"] == 0.0001
    assert body["sources"][0]["summary"] == "Fiche Leto."
    assert body["sources"][0]["published_at"].startswith("2026-11-20")


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_chat_refuses_empty_or_too_long_questions(client, question):
    assert client.post("/chat", json={"question": question}).status_code == 422


def test_chat_without_key_says_so(client, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    response = client.post("/chat", json={"question": "Mémoire d'agent ?"})
    assert response.status_code == 503 and "OPENROUTER_API_KEY" in response.json()["detail"]


@pytest.mark.parametrize("error", [llm.LLMError("3 essais"), requests.HTTPError("402")])
def test_chat_when_openrouter_fails(client, monkeypatch, error):
    def broken(question):
        raise error
    monkeypatch.setattr(main, "answer", broken)
    response = client.post("/chat", json={"question": "Mémoire d'agent ?"})
    assert response.status_code == 502 and "OpenRouter" in response.json()["detail"]


# --- Front : app/data.py ---------------------------------------------------------------------

def test_front_shows_the_api_message(client, monkeypatch):
    """Sans clé, le front reçoit le message clair de l'API (affiché par st.error, sans planter)."""
    def via_test_client(url, json, timeout):
        response = client.post("/chat", json=json)
        response.ok = response.is_success  # httpx dit is_success là où requests dit ok
        return response

    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setattr(data.requests, "post", via_test_client)
    with pytest.raises(data.ApiError, match="OPENROUTER_API_KEY"):
        data.ask_radar("Mémoire d'agent ?")


def test_front_when_api_is_down(monkeypatch):
    def down(url, json, timeout):
        raise requests.ConnectionError()
    monkeypatch.setattr(data.requests, "post", down)
    with pytest.raises(data.ApiError, match="ne répond pas"):
        data.ask_radar("Mémoire d'agent ?")
