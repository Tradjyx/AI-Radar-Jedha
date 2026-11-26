"""Tests hors ligne des fiches en français (processing/summarize.py) : ni réseau ni Neon.

OpenRouter est remplacé par une fausse fonction `requests.post`, la base par une fausse connexion.
Lancement : python -m pytest tests/test_summarize.py
"""
import re
from pathlib import Path

import pytest
import requests

from core import llm
from processing import summarize as sm

GOOD = ("Méthode FastKV qui compresse le cache d'attention des LLM et divise par deux la mémoire "
        "utilisée. Utile aux équipes qui servent des LLM sur de longs contextes avec peu de GPU.")
THREE_SENTENCES = "Modèle X qui unifie texte et image. Il atteint l'état de l'art. Utile aux équipes de recherche."
ENGLISH = ("A method that halves the memory needed to fine-tune large language models without any "
           "loss of quality on the reported benchmarks. Useful for teams that train models on a "
           "single graphics card with the help of this work.")


# --- Appel à OpenRouter ----------------------------------------------------------------------

class FakeResponse:
    def __init__(self, status=200, fiche=GOOD):
        self.status_code, self.fiche = status, fiche

    def json(self):
        return {"choices": [{"message": {"content": self.fiche}}], "usage": {"cost": 0.00004}}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


@pytest.fixture
def api(monkeypatch):
    """Remplace requests.post : `api.answers` = réponses (ou exceptions), dans l'ordre."""
    class Api:
        answers, calls = [], []

        def post(self, url, **kwargs):
            self.calls.append(kwargs)
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

    fake = Api()
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm.requests, "post", fake.post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    return fake


def test_asks_without_reasoning_and_with_cost(api):
    api.answers = [FakeResponse()]
    assert sm.ask_llm("Mon titre", "Mon abstract") == (GOOD, 0.00004)
    sent = api.calls[0]["json"]
    assert sent["reasoning"] == {"enabled": False} and sent["usage"] == {"include": True}
    assert sent["messages"][0] == {"role": "system", "content": sm.PROMPT}
    assert sent["messages"][1]["content"] == "Titre : Mon titre\n\nAbstract : Mon abstract"
    assert api.calls[0]["headers"]["Authorization"] == "Bearer test-key"


def test_rejected_fiche_is_sent_back_for_correction(api):
    api.answers = [FakeResponse()]
    sm.ask_llm("T", "A", rejected=THREE_SENTENCES)
    messages = api.calls[0]["json"]["messages"]
    assert messages[2:] == [{"role": "assistant", "content": THREE_SENTENCES},
                            {"role": "user", "content": sm.RETRY}]


def test_retries_when_the_service_is_busy_or_unreachable(api):
    api.answers = [FakeResponse(503), requests.ConnectionError(), FakeResponse()]
    assert sm.ask_llm("T", "A")[0] == GOOD
    api.answers = [FakeResponse(429)] * 3
    with pytest.raises(RuntimeError, match="3 essais"):
        sm.ask_llm("T", "A")


def test_refused_key_stops_at_once(api):
    api.answers = [FakeResponse(401)]
    with pytest.raises(requests.HTTPError):
        sm.ask_llm("T", "A")
    assert len(api.calls) == 1


# --- Format de la fiche ----------------------------------------------------------------------

def test_is_valid():
    assert sm.is_valid(GOOD)
    assert not sm.is_valid(THREE_SENTENCES)
    assert not sm.is_valid(GOOD.replace("Utile aux", "Pour les"))  # public non annoncé
    assert not sm.is_valid(GOOD + " " + "x" * 200)                 # coupée dans la carte
    assert not sm.is_valid(ENGLISH)


def test_prompt_comes_from_the_text_file():
    assert sm.PROMPT == (Path(sm.__file__).parent / "fiche_prompt.txt").read_text()
    assert sm.METHOD.endswith(f"· prompt-v{sm.PROMPT_VERSION}")


# --- Écriture dans la base -------------------------------------------------------------------

class FakeDb:
    def __init__(self, rows):
        self.rows, self.selects, self.updates, self.commits = rows, [], [], 0

    def execute(self, sql, params):
        if sql.startswith("UPDATE"):
            self.updates.append(params)
            return None
        self.selects.append((sql, params))
        return self

    def fetchall(self):
        return self.rows

    def commit(self):
        self.commits += 1


def fake_llm(script):
    """Remplace ask_llm : `script` = {titre : [1re fiche, 2e fiche]}."""
    def ask(title, abstract, rejected=None):
        return script[title][1 if rejected else 0], 0.00004
    return ask


ROWS = [{"id": 1, "title": "A", "abstract": "a"}, {"id": 2, "title": "B", "abstract": "b"},
        {"id": 3, "title": "C", "abstract": "c"}]
SCRIPT = {"A": [GOOD], "B": [THREE_SENTENCES, GOOD], "C": [ENGLISH, ENGLISH]}


def test_writes_valid_fiches_one_by_one(monkeypatch):
    monkeypatch.setattr(sm, "ask_llm", fake_llm(SCRIPT))
    db = FakeDb(ROWS)
    report = sm.summarize(db)
    assert db.updates == [(GOOD, sm.METHOD, 1), (GOOD, sm.METHOD, 2)]  # B réussi au 2e essai
    assert db.commits == 2
    assert report == {"articles": 3, "written": 2, "rejected": ["C"], "cost": pytest.approx(5 * 0.00004)}


def test_dry_run_prints_and_writes_nothing(monkeypatch, capsys):
    monkeypatch.setattr(sm, "ask_llm", fake_llm(SCRIPT))
    db = FakeDb(ROWS)
    sm.summarize(db, dry_run=True)
    assert db.updates == [] and db.commits == 0
    out = capsys.readouterr().out
    assert "✓ [1] A" in out and "✗ [3] C" in out


def test_selects_hf_articles_without_fiche():
    db = FakeDb([])
    sm.summarize(db, limit=20)
    sql, params = db.selects[0]
    assert "a.summary IS NULL" in sql and params == {"source": "huggingface", "limit": 20}
    sm.summarize(db, redo_all=True)
    assert "summary" not in db.selects[1][0].split("WHERE")[1]


def test_both_dags_share_the_dataset_uri():
    dags = Path(__file__).resolve().parents[1] / "dags"
    hf = (dags / "huggingface/ai_radar_huggingface.py").read_text()
    summarize = (dags / "summarize/ai_radar_summarize.py").read_text()
    assert re.findall(r'Dataset\("([^"]+)"\)', hf) == re.findall(r'Dataset\("([^"]+)"\)', summarize) \
        == ["neon://articles"]
    assert "outlets=[ARTICLES]" in hf and 'SOURCE = "huggingface"' in summarize
