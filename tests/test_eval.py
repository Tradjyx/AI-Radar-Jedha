"""Tests hors ligne de l'évaluation du chat (eval/) et des réglages qu'elle passe au chat (rag/) :
ni réseau, ni Neon, ni modèle d'embeddings.
Lancement : python -m pytest tests/test_eval.py
"""
import json
from pathlib import Path

import pytest

from eval.answer import answer_checks
from eval.retrieval import first_rank, retrieval_scores
from rag import answer as ra
from rag import retrieval as rr

DATASET = Path(__file__).resolve().parent.parent / "eval" / "golden_dataset.json"

IN_TOPIC = {"id": "q01", "type": "dans_le_sujet", "expected_ids": [7, 9]}
OFF_TOPIC = {"id": "q09", "type": "hors_sujet", "expected_ids": []}
EDGE = {"id": "q10", "type": "limite", "expected_ids": []}
REFERENCE_DATE = "2026-11-25T00:00:00+00:00"


# --- eval/retrieval.py -----------------------------------------------------------------------

def test_first_rank():
    assert first_rank([9], [3, 9, 7]) == 2
    assert first_rank([9], [3, 4]) is None


def test_in_topic_found_at_rank_2():
    assert retrieval_scores(IN_TOPIC, [3, 9, 7]) == {"found": True, "rank": 2, "reciprocal_rank": 0.5}


def test_in_topic_missed():
    assert retrieval_scores(IN_TOPIC, [3, 4]) == {"found": False, "rank": None, "reciprocal_rank": 0.0}


def test_off_topic_is_blocked_only_without_sources():
    assert retrieval_scores(OFF_TOPIC, []) == {"blocked": True}
    assert retrieval_scores(OFF_TOPIC, [3]) == {"blocked": False}


def test_edge_question_counts_its_sources():
    assert retrieval_scores(EDGE, [3, 4]) == {"n_sources": 2}


# --- eval/answer.py --------------------------------------------------------------------------

def test_expected_article_cited():
    assert answer_checks(IN_TOPIC, "Réponse [2].", [9], n_sources=3)["expected_cited"] is True
    assert answer_checks(IN_TOPIC, "Réponse [1].", [3], n_sources=3)["expected_cited"] is False


def test_citation_beyond_the_sources_is_invalid():
    assert answer_checks(EDGE, "A [1]. B [9].", [3], n_sources=8)["citations_valid"] is False
    assert answer_checks(EDGE, "A [1-3].", [3], n_sources=3)["citations_valid"] is True


def test_answer_over_100_words():
    checks = answer_checks(EDGE, "mot " * 101, [], n_sources=0)
    assert checks["words"] == 101 and checks["short_enough"] is False


def test_citations_are_not_counted_as_words():
    text = "mot " * 98 + "fin [1]. Autre [2, 3]."
    checks = answer_checks(EDGE, text, [], n_sources=3)
    assert checks["words"] == 100 and checks["short_enough"] is True


def test_off_topic_needs_the_fixed_answer():
    assert answer_checks(OFF_TOPIC, ra.NO_SOURCE, [], n_sources=0)["no_source"] is True
    assert answer_checks(OFF_TOPIC, "Réponse [1].", [3], n_sources=1)["no_source"] is False


# --- eval/golden_dataset.json ----------------------------------------------------------------

def test_golden_dataset_is_consistent():
    dataset = json.loads(DATASET.read_text())
    ids = set()
    for question in dataset["questions"]:
        ids.add(question["id"])
        assert question["type"] in ("dans_le_sujet", "hors_sujet", "limite")
        # Dans le sujet : au moins un article attendu ; sinon, aucun
        assert bool(question["expected_ids"]) == (question["type"] == "dans_le_sujet")
        # Coupure du corpus : aucun article attendu après max_article_id
        for article_id in question["expected_ids"]:
            assert article_id <= dataset["max_article_id"]
    assert len(dataset["questions"]) == len(ids) == 50


# --- eval/run.py -----------------------------------------------------------------------------

def test_tracking_uri_uses_the_direct_host_and_the_mlflow_schema():
    run = pytest.importorskip("eval.run")  # sans mlflow (requirements-dev.txt), le test est sauté
    url = "postgresql://user:pw@ep-cool-1-pooler.eu-central-1.aws.neon.tech/neondb?sslmode=require"
    assert run.tracking_uri(url) == (
        "postgresql+psycopg://user:pw@ep-cool-1.eu-central-1.aws.neon.tech/neondb"
        "?sslmode=require&options=-csearch_path%3Dmlflow")


# --- Réglages passés au chat (rag/) ----------------------------------------------------------

def test_max_id_and_now_reach_the_sql(monkeypatch):
    calls = []

    class FakeVector:
        def tolist(self):
            return [0.1, 0.2]

    class FakeModel:
        def encode(self, text):
            return FakeVector()

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql, params):
            calls.append((sql, params))
            return self

        def fetchall(self):
            return []

    monkeypatch.setattr(rr, "get_model", lambda: FakeModel())
    monkeypatch.setattr(rr, "get_connection", lambda: FakeConnection())
    rr.retrieve_articles("Mémoire d'agent ?")
    rr.retrieve_articles("Mémoire d'agent ?", max_id=1993, now=REFERENCE_DATE)
    # par défaut, aucune coupure et les jours se comptent depuis maintenant
    assert calls[0][1]["max_id"] is None and calls[0][1]["now"] is None
    assert calls[1][1]["max_id"] == 1993 and calls[1][1]["now"] == REFERENCE_DATE
    assert "id <= CAST(%(max_id)s AS integer)" in calls[1][0]
    assert "COALESCE(CAST(%(now)s AS timestamptz), NOW())" in calls[1][0]


def test_answer_passes_its_settings_to_the_search(monkeypatch):
    asked = []

    def retrieve(question, limit, min_similarity, max_id, **period):
        asked.append((limit, min_similarity, max_id))
        return []

    monkeypatch.setattr(ra, "retrieve_articles", retrieve)
    monkeypatch.setattr(ra, "to_english", lambda question: (question, 0.0))  # pas d'appel LLM
    ra.answer("Mémoire d'agent ?")
    ra.answer("Mémoire d'agent ?", limit=5, min_similarity=0.5, max_id=1993)
    assert asked == [(ra.LIMIT, ra.MIN_SIMILARITY, None), (5, 0.5, 1993)]


def test_answer_passes_the_reference_date_to_the_search(monkeypatch):
    asked = []

    def retrieve(question, limit, min_similarity, days, min_days, max_id, now):
        asked.append((min_days, days, now))
        return []

    monkeypatch.setattr(ra, "retrieve_articles", retrieve)
    monkeypatch.setattr(ra, "to_english", lambda question: (question, 0.0))  # pas d'appel LLM
    ra.answer("Quoi de neuf sur les agents la semaine dernière ?")
    ra.answer("Quoi de neuf sur les agents la semaine dernière ?", now=REFERENCE_DATE)
    # par défaut, le chat compte les jours depuis maintenant (NOW() dans le SQL)
    assert asked == [(7, 14, None), (7, 14, REFERENCE_DATE)]
