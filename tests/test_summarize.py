"""Tests hors ligne des fiches en français (processing/summarize.py).

Ni réseau ni Neon : OpenRouter est remplacé par une fonction `post` factice (client) ou par un
faux client (traitement), la base par une fausse connexion qui enregistre les requêtes.

Lancement : python -m pytest tests/test_summarize.py
"""
import re
from pathlib import Path

import pytest
import requests

from processing import summarize as sm

KEY = "sk-or-test-0123456789"
GOOD = ("Une méthode qui réduit de moitié la mémoire nécessaire pour adapter un grand modèle de "
        "langue, sans perte de qualité sur les tests publiés. Utile aux équipes qui entraînent "
        "des modèles avec une seule carte graphique.")
GOOD_2 = ("Un jeu de données de vidéos annotées pour apprendre aux robots à saisir des objets dans "
          "une cuisine. Utile aux équipes de robotique qui veulent tester leurs agents sur des "
          "tâches de manipulation réalistes.")
LONG = GOOD + " " + GOOD  # plus de 60 mots
ENGLISH = ("A method that halves the memory needed to fine-tune large language models without any "
           "loss of quality on the reported benchmarks. Useful for teams that train models on a "
           "single graphics card with the help of this work.")
SHORT = "Un agent qui planifie. Utile aux roboticiens."


# --- OpenRouter factice ----------------------------------------------------------------------

class FakeResponse:
    def __init__(self, status=200, data=None, text=""):
        self.status_code, self.data, self.text = status, data, text

    def json(self):
        if self.data is None:
            raise ValueError("pas du JSON")
        return self.data


def completion(text, cost=0.00004, finish="stop"):
    return FakeResponse(200, {
        "choices": [{"message": {"content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 400, "completion_tokens": 90, "cost": cost},
    })


class FakePost:
    """Remplace requests.post : renvoie (ou lève) les réponses prévues, dans l'ordre."""

    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def __call__(self, url, json, headers, timeout):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def client(*responses, sleeps=None):
    return sm.OpenRouterClient(api_key=KEY, model="qwen/qwen3.7-flash", post=FakePost(*responses),
                               sleep=(sleeps.append if sleeps is not None else lambda s: None))


# --- Client OpenRouter -----------------------------------------------------------------------

def test_payload_disables_reasoning_and_asks_for_cost(monkeypatch):
    monkeypatch.setenv("SUMMARY_MODEL", "deepseek/deepseek-v4.1-flash")
    post = FakePost(completion(GOOD, cost=0.00003))
    c = sm.OpenRouterClient(api_key=KEY, post=post)
    reply = c.complete(sm.build_messages("Titre", "Abstract"))
    sent = post.calls[0]
    assert sent["url"] == sm.OPENROUTER_URL
    assert sent["json"]["model"] == "deepseek/deepseek-v4.1-flash"
    assert sent["json"]["reasoning"] == {"enabled": False}
    assert sent["json"]["usage"] == {"include": True}
    assert sent["json"]["max_tokens"] == sm.MAX_TOKENS
    assert sent["headers"]["Authorization"] == f"Bearer {KEY}"
    assert sent["timeout"] == sm.TIMEOUT
    assert reply == {"text": GOOD, "finish_reason": "stop", "prompt_tokens": 400,
                     "completion_tokens": 90, "cost": 0.00003}


def test_empty_summary_model_means_default(monkeypatch):
    monkeypatch.setenv("SUMMARY_MODEL", "")  # ligne copiée de .env.exemple
    assert sm.current_model() == sm.DEFAULT_MODEL
    assert sm.summary_method(sm.current_model()) == f"{sm.DEFAULT_MODEL} · {sm.PROMPT_VERSION}"


def test_missing_key_is_fatal(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(sm.FatalLLMError, match="OPENROUTER_API_KEY"):
        sm.OpenRouterClient()


def test_retries_on_rate_limit_server_error_and_network():
    sleeps = []
    c = client(FakeResponse(429), requests.ConnectionError("coupé"), completion(GOOD), sleeps=sleeps)
    assert c.complete([])["text"] == GOOD
    assert len(c.post.calls) == 3
    assert sleeps == [sm.RETRY_WAIT, 2 * sm.RETRY_WAIT]


def test_gives_up_after_retries_without_stopping_the_run():
    c = client(FakeResponse(503), FakeResponse(502), FakeResponse(500))
    with pytest.raises(sm.LLMError) as e:
        c.complete([])
    assert not isinstance(e.value, sm.FatalLLMError)
    assert len(c.post.calls) == sm.RETRIES + 1


def test_provider_error_in_a_200_is_retried():
    c = client(FakeResponse(200, {"error": {"message": "provider down"}}), completion(GOOD))
    assert c.complete([])["text"] == GOOD


@pytest.mark.parametrize("status", [401, 402, 403])
def test_refused_key_is_fatal_at_once_and_never_shows_the_key(status):
    c = client(FakeResponse(status, {"error": {"message": "No auth credentials found"}}))
    with pytest.raises(sm.FatalLLMError) as e:
        c.complete([])
    assert len(c.post.calls) == 1
    assert f"HTTP {status}" in str(e.value) and KEY not in str(e.value)


def test_other_client_error_is_not_retried():
    c = client(FakeResponse(400, {"error": {"message": "bad model"}}))
    with pytest.raises(sm.LLMError, match="bad model"):
        c.complete([])
    assert len(c.post.calls) == 1


# --- Contrôle des fiches ---------------------------------------------------------------------

def test_check_summary():
    assert sm.check_summary(GOOD) == []
    assert sm.check_summary(LONG) == [f"plus de {sm.MAX_WORDS} mots"]
    assert sm.check_summary(ENGLISH) == ["pas en français (en)"]
    assert sm.check_summary(SHORT) == ["langue non reconnue"]
    assert sm.check_summary("") == ["réponse vide"]
    assert "réponse tronquée" in sm.check_summary(GOOD, finish_reason="length")


def test_tidy_removes_wrapping_quotes_and_spaces():
    assert sm.tidy(f"  « {GOOD} »\n") == GOOD
    assert sm.tidy(f'"{GOOD}"') == GOOD
    assert sm.tidy("Le modèle « X » aide.") == "Le modèle « X » aide."


def test_prompt_carries_title_and_abstract():
    messages = sm.build_messages("Mon titre", "Mon abstract")
    assert messages[0] == {"role": "system", "content": sm.SYSTEM_PROMPT}
    assert "Mon titre" in messages[1]["content"] and "Mon abstract" in messages[1]["content"]


# --- Faux client et fausse base --------------------------------------------------------------

class FakeClient:
    """Répond selon le titre de l'article et le numéro de l'essai ; sans état, donc sûr entre
    plusieurs fils. `script` : {titre: [réponse du 1er essai, du 2e]} ; une exception est levée."""
    model = "test/model"

    def __init__(self, script):
        self.script = script

    def complete(self, messages):
        title = re.search(r"Titre : (.*)", messages[1]["content"]).group(1)
        reply = self.script[title][(len(messages) - 2) // 2]
        if isinstance(reply, Exception):
            raise reply
        return {"text": reply, "finish_reason": "stop", "prompt_tokens": 400,
                "completion_tokens": 90, "cost": 0.00004}


class NoCallClient:
    model = "test/model"

    def complete(self, messages):
        raise AssertionError("aucun appel au LLM attendu")


class FakeResult:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return self.rows


class FakeDb:
    """Renvoie `rows` à toute sélection, enregistre les UPDATE et les commits."""

    def __init__(self, rows):
        self.rows, self.selects, self.updates, self.commits = rows, [], [], 0

    def execute(self, sql, params=None):
        if sql.startswith("UPDATE"):
            self.updates.append(params)
            return None
        self.selects.append((sql, params))
        return FakeResult(self.rows)

    def commit(self):
        self.commits += 1


def article(i, title=None, theme="Vision", length=1500, latex=False):
    return {"id": i, "title": title or f"Papier {i}", "abstract": "x" * length, "theme": theme,
            "source": "huggingface", "has_latex": latex}


# --- Une fiche -------------------------------------------------------------------------------

def test_out_of_template_summary_is_asked_again_once():
    c = FakeClient({"A": [LONG, GOOD]})
    r = sm.summarize_article(c, article(1, "A"))
    assert r["summary"] == GOOD and r["issues"] == []
    assert r["cost"] == pytest.approx(0.00008)  # les deux essais sont payés
    assert r["prompt_tokens"] == 800


def test_retry_shows_the_model_its_answer_and_the_problem():
    seen = []

    class Spy(FakeClient):
        def complete(self, messages):
            seen.append(messages)
            return super().complete(messages)

    sm.summarize_article(Spy({"A": [ENGLISH, GOOD]}), article(1, "A"))
    retry = seen[1]
    assert retry[2] == {"role": "assistant", "content": ENGLISH}
    assert "pas en français" in retry[3]["content"]


def test_second_bad_summary_is_a_failure_with_its_reason():
    r = sm.summarize_article(FakeClient({"A": [ENGLISH, ENGLISH]}), article(1, "A"))
    assert r["summary"] is None
    assert r["issues"] == ["pas en français (en)"]
    assert r["text"] == ENGLISH


# --- Traitement ------------------------------------------------------------------------------

def test_process_writes_accepted_summaries_and_reports_cost():
    db = FakeDb([article(1, "A"), article(2, "B"), article(3, "C")])
    c = FakeClient({"A": [GOOD], "B": [LONG, GOOD_2], "C": [ENGLISH, ENGLISH]})
    report = sm.process(db, c)
    method = "test/model · " + sm.PROMPT_VERSION
    assert sorted((u["id"], u["summary"], u["method"]) for u in db.updates) == [
        (1, GOOD, method), (2, GOOD_2, method)]
    assert db.commits == 2  # un commit par fiche écrite
    assert (report["selected"], report["attempted"], report["ok"], report["written"]) == (3, 3, 2, 2)
    assert report["failures"] == [("C", ["pas en français (en)"])]
    assert report["cost"] == pytest.approx(5 * 0.00004)  # A : 1 essai, B : 2, C : 2
    assert report["prompt_tokens"] == 5 * 400 and report["completion_tokens"] == 5 * 90
    assert [r["id"] for r in report["results"]] == [1, 2, 3]  # ordre des articles
    assert not sm.run_failed(report)


def test_api_error_on_one_article_does_not_fail_the_run():
    db = FakeDb([article(1, "A"), article(2, "B")])
    report = sm.process(db, FakeClient({"A": [GOOD], "B": [sm.LLMError("HTTP 503 (après 3 essais)")]}))
    assert report["written"] == 1
    assert report["failures"] == [("B", ["appel en échec : HTTP 503 (après 3 essais)"])]
    assert not sm.run_failed(report)


def test_run_fails_when_no_article_succeeds():
    db = FakeDb([article(1, "A"), article(2, "B")])
    err = sm.LLMError("HTTP 503")
    report = sm.process(db, FakeClient({"A": [err], "B": [err]}))
    assert report["written"] == 0 and sm.run_failed(report)
    assert not sm.run_failed(sm.process(FakeDb([]), FakeClient({})))  # rien à faire : pas d'échec


def test_fatal_error_stops_the_run():
    db = FakeDb([article(i, f"T{i}") for i in range(1, 9)])
    script = {f"T{i}": [sm.FatalLLMError("HTTP 402")] for i in range(1, 9)}
    with pytest.raises(sm.FatalLLMError):
        sm.process(db, FakeClient(script))
    assert db.updates == []


def test_selection_targets_missing_or_outdated_summaries_of_one_source():
    db = FakeDb([])
    sm.process(db, FakeClient({}), source="huggingface", limit=20)
    sql, params = db.selects[0]
    assert "r.source = %(source)s" in sql and params["source"] == "huggingface"
    assert "summary_method IS DISTINCT FROM %(method)s" in sql
    assert params["method"] == "test/model · " + sm.PROMPT_VERSION
    assert "LIMIT %(limit)s" in sql and params["limit"] == 20


def test_all_redoes_every_summary_and_ids_replace_the_source():
    db = FakeDb([])
    sm.process(db, FakeClient({}), reprocess_all=True, ids=[12, 345])
    sql, params = db.selects[0]
    assert "summary" not in sql.split("FROM")[1]
    assert "a.id = ANY(%(ids)s)" in sql and params["ids"] == [12, 345]
    assert "r.source" not in sql.split("WHERE")[1]


def test_dry_run_counts_without_calling_the_llm():
    db = FakeDb([article(1), article(2)])
    report = sm.process(db, NoCallClient(), dry_run=True)
    assert report["selected"] == 2 and report["attempted"] == 0
    assert db.updates == [] and db.commits == 0
    assert "dry-run : aucun appel" in "\n".join(sm.report_lines(report, dry_run=True))


def test_dry_run_without_client_needs_no_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert sm.process(FakeDb([article(1)]), dry_run=True)["selected"] == 1


def test_trial_calls_the_llm_writes_nothing_and_ignores_new_columns():
    rows = [article(i, f"T{i}", theme=f"thème {i % 3}", length=800 + 40 * i) for i in range(1, 31)]
    db = FakeDb(rows)
    report = sm.process(db, FakeClient({f"T{i}": [GOOD] for i in range(1, 31)}),
                        dry_run=True, sample=5)
    assert report["attempted"] == 5 and report["ok"] == 5
    assert db.updates == [] and db.commits == 0
    sql, _ = db.selects[0]
    assert "summary" not in sql.split("FROM")[1]  # marche avant la création des colonnes
    text = "\n".join(sm.trial_lines(report))
    assert text.count("■") == 5 and "Ids (pour rejouer" in text


# --- Échantillon -----------------------------------------------------------------------------

def sample_pool():
    themes = ["Vision", "LLM & NLP", "Agents & robotique", "Audio & parole", "Santé & sciences"]
    return [article(i, theme=themes[i % 5], length=700 + 20 * i, latex=i in (17, 41))
            for i in range(1, 61)]


def test_sample_is_reproducible_and_varied():
    pool = sample_pool()
    picked = sm.pick_sample(pool, 20)
    assert [r["id"] for r in picked] == [r["id"] for r in sm.pick_sample(list(reversed(pool)), 20)]
    assert len({r["id"] for r in picked}) == 20
    assert any(r["has_latex"] for r in picked)
    lengths = sorted(len(r["abstract"]) for r in pool)
    assert sum(len(r["abstract"]) <= lengths[15] for r in picked) >= 3
    assert sum(len(r["abstract"]) >= lengths[45] for r in picked) >= 3
    assert len({r["theme"] for r in picked}) == 5


def test_sample_of_a_small_pool_takes_everything():
    pool = sample_pool()[:7]
    assert sm.pick_sample(pool, 20) == pool


# --- Bilan, ligne de commande, DAG -----------------------------------------------------------

def test_report_lines_show_cost_and_failures_by_reason():
    report = {"selected": 3, "attempted": 3, "ok": 2, "written": 2, "method": "m · prompt-v1",
              "prompt_tokens": 1200, "completion_tokens": 270, "cost": 0.000123,
              "failures": [("C", ["pas en français (en)"])], "results": [], "articles": []}
    text = "\n".join(sm.report_lines(report))
    assert "coût 0,00012 $" in text
    assert "pas en français (en) 1" in text and "✗ C" in text


def test_main_refuses_sample_without_dry_run(monkeypatch):
    monkeypatch.setattr("sys.argv", ["summarize", "--sample", "20"])
    with pytest.raises(SystemExit):
        sm.main()


def test_both_dags_share_the_dataset_uri():
    dags = Path(__file__).resolve().parents[1] / "dags"
    uris = [re.findall(r'Dataset\("([^"]+)"\)', (dags / f).read_text())
            for f in ("huggingface/ai_radar_huggingface.py", "summarize/ai_radar_summarize.py")]
    assert uris[0] == uris[1] == ["neon://articles"]
    assert "outlets=[ARTICLES]" in (dags / "huggingface/ai_radar_huggingface.py").read_text()
    assert 'SOURCES = ["huggingface"]' in (dags / "summarize/ai_radar_summarize.py").read_text()
