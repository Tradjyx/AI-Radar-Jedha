"""Tests hors ligne du profil qui s'améliore (core/profile.py, POST /chat avec user_id) :
ni Neon, ni modèle d'embeddings. Lancement : python -m pytest tests/test_profile.py
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import main
from core.profile import HALF_LIFE_HOURS, WEIGHTS, combine, recency, unit

AGENTS, VISION = np.array([1.0, 0.0]), np.array([0.0, 1.0])  # deux thèmes « perpendiculaires »
SOURCE = {"n": 1, "id": 7, "title": "Leto", "url": "https://example.org/7",
          "published_at": None, "summary": None, "abstract": "Agent memory."}


def similarity(a, b):
    return float(unit(a) @ unit(b))


# --- Mémoire courte : un signal perd la moitié de son poids par demi-vie -----------------------

NOW = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)


def test_recency_halves_every_half_life():
    assert recency(NOW, NOW) == pytest.approx(1.0)
    assert recency(NOW - timedelta(hours=HALF_LIFE_HOURS), NOW) == pytest.approx(0.5)
    assert recency(NOW - timedelta(hours=2 * HALF_LIFE_HOURS), NOW) == pytest.approx(0.25)
    assert recency(NOW + timedelta(minutes=5), NOW) == pytest.approx(1.0)  # horloges décalées


def test_recent_question_outweighs_old_like():
    old_like = (WEIGHTS["like"] * recency(NOW - timedelta(days=3), NOW), AGENTS)
    new_question = (WEIGHTS["chat"] * recency(NOW, NOW), VISION)
    profile = combine([old_like, new_question])
    assert similarity(profile, VISION) > similarity(profile, AGENTS)


# --- La moyenne pondérée ---------------------------------------------------------------------

def test_nothing_to_average_gives_no_profile():
    assert combine([]) is None


def test_like_pulls_the_profile_towards_the_article():
    start = combine([(WEIGHTS["interests"], AGENTS)])
    after = combine([(WEIGHTS["interests"], AGENTS), (WEIGHTS["like"], VISION)])
    assert similarity(after, VISION) > similarity(start, VISION)


def test_dislike_pushes_the_profile_away_from_the_article():
    start = combine([(WEIGHTS["interests"], AGENTS + VISION)])
    after = combine([(WEIGHTS["interests"], AGENTS + VISION), (WEIGHTS["dislike"], VISION)])
    assert similarity(after, VISION) < similarity(start, VISION)


def test_a_like_weighs_more_than_a_click():
    clicked = combine([(WEIGHTS["interests"], AGENTS), (WEIGHTS["click"], VISION)])
    liked = combine([(WEIGHTS["interests"], AGENTS), (WEIGHTS["like"], VISION)])
    assert similarity(liked, VISION) > similarity(clicked, VISION)


def test_profile_has_length_one():
    assert np.linalg.norm(combine([(3.0, AGENTS), (1.0, VISION)])) == pytest.approx(1.0)


# --- Les questions au chat deviennent des signaux --------------------------------------------

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    return TestClient(main.app)


@pytest.fixture
def remembered(monkeypatch):
    calls = []
    monkeypatch.setattr(main, "remember_question", lambda user_id, q: calls.append((user_id, q)))
    return calls


def answer_with(sources):
    return lambda question: {"answer": "Réponse [1].", "sources": sources, "cost": 0.0}


def test_question_with_sources_becomes_a_signal(client, monkeypatch, remembered):
    monkeypatch.setattr(main, "answer", answer_with([SOURCE]))
    assert client.post("/chat", json={"question": "Mémoire d'agent ?", "user_id": 3}).status_code == 200
    assert remembered == [(3, "Mémoire d'agent ?")]


def test_off_topic_question_does_not_move_the_profile(client, monkeypatch, remembered):
    monkeypatch.setattr(main, "answer", answer_with([]))
    client.post("/chat", json={"question": "Recette de la tarte tatin ?", "user_id": 3})
    assert remembered == []


def test_question_without_user_is_not_recorded(client, monkeypatch, remembered):
    monkeypatch.setattr(main, "answer", answer_with([SOURCE]))
    client.post("/chat", json={"question": "Mémoire d'agent ?"})
    assert remembered == []


def test_recording_failure_does_not_block_the_answer(client, monkeypatch):
    monkeypatch.setattr(main, "answer", answer_with([SOURCE]))
    import rag.retrieval

    def broken_model():
        raise RuntimeError("modèle indisponible")
    monkeypatch.setattr(rag.retrieval, "get_model", broken_model)
    response = client.post("/chat", json={"question": "Mémoire d'agent ?", "user_id": 3})
    assert response.status_code == 200 and response.json()["answer"] == "Réponse [1]."
