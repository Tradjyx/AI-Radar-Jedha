"""Tests hors ligne de la source Hugging Face : collecteur et règles de sélection du nettoyage.

Ni réseau ni Neon : l'API est remplacée par une fonction `get` factice, la base par une fausse
connexion qui imite les quelques requêtes de processing/clean.py.
La fixture contient 4 papiers du 24/11/2026, tels que l'API les renvoie.

Lancement : python -m pytest tests/test_huggingface.py
"""
import copy
import json
import random
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests

from core.db import REQUIRED_FIELDS
from ingestion import huggingface as hf
from processing import clean

FIXTURE = Path(__file__).parent / "fixtures" / "hf-daily-papers-2026-11-24.json"
DAY = date(2026, 11, 24)  # un mardi


@pytest.fixture
def items():
    return json.loads(FIXTURE.read_text())


# --- API factice -----------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def json(self):
        return self.data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeApi:
    """Remplace requests.get : la fixture pour le 24/11 (paginée), une liste vide les autres jours.
    `statuses` : codes d'erreur à renvoyer d'abord (ex. [429]) ; `ignore_p` : toujours la 1re
    page ; `later_status` : code renvoyé pour toute page après la 1re."""

    def __init__(self, items, statuses=(), ignore_p=False, later_status=None, errors=()):
        self.items, self.statuses, self.calls = items, list(statuses), []
        self.ignore_p, self.later_status, self.errors = ignore_p, later_status, list(errors)

    def __call__(self, url, params, headers, timeout):
        self.calls.append({"url": url, "params": dict(params), "headers": headers})
        if self.errors:
            raise self.errors.pop(0)
        if self.statuses:
            return FakeResponse(None, self.statuses.pop(0))
        if params["p"] and self.later_status:
            return FakeResponse(None, self.later_status)
        data = self.items if params["date"] == DAY.isoformat() else []
        start = 0 if self.ignore_p else params["p"] * params["limit"]
        return FakeResponse(data[start:start + params["limit"]])


# --- Collecteur : payload --------------------------------------------------------------------

def test_to_article_maps_fields(items):
    item = items[0]  # 194 votes, sans ai_summary
    paper = item["paper"]
    a = hf.to_article(item, DAY)
    assert a["external_id"] == a["arxiv_id"] == paper["id"] == "2611.29897"
    assert a["title"] == paper["title"]
    assert a["content"] == paper["summary"]
    assert a["authors"] == [au["name"] for au in paper["authors"]]
    assert a["categories"] is None and a["primary_category"] is None
    assert a["url"] == "https://huggingface.co/papers/2611.29897"
    assert a["pdf_url"] == "https://arxiv.org/pdf/2611.29897"
    assert a["published_at"] == paper["submittedOnDailyAt"]
    assert a["upvotes"] == 194
    assert a["ai_summary"] is None
    assert a["github_repo"] == paper["githubRepo"]
    assert a["hf_date"] == "2026-11-24"
    assert a["raw"] is item


def test_to_article_keeps_ai_summary_and_keywords(items):
    item = next(it for it in items if it["paper"].get("ai_summary"))
    a = hf.to_article(item, DAY)
    assert a["ai_summary"] == item["paper"]["ai_summary"]
    assert a["ai_keywords"] == item["paper"].get("ai_keywords", [])


def test_payload_respects_db_contract(items):
    for item in items:
        a = hf.to_article(item, DAY)
        for field in REQUIRED_FIELDS:
            assert a[field], f"{field} vide pour {a['external_id']}"
        json.dumps(a, default=str)  # stockable tel quel dans payload (JSONB)


def test_published_at_falls_back_to_arxiv_date(items):
    item = copy.deepcopy(items[0])
    del item["paper"]["submittedOnDailyAt"]
    assert hf.to_article(item, DAY)["published_at"] == item["paper"]["publishedAt"]


# --- Collecteur : appels à l'API -------------------------------------------------------------

def test_one_call_per_day_with_pause_and_user_agent(items):
    api, sleeps = FakeApi(items), []
    days = hf.days_between(date(2026, 11, 22), DAY)  # dimanche, lundi, mardi
    articles = hf.fetch_huggingface(days, get=api, sleep=sleeps.append)
    assert [c["params"]["date"] for c in api.calls] == ["2026-11-22", "2026-11-23", "2026-11-24"]
    assert all(c["headers"]["User-Agent"] == "ai-radar-student-project" for c in api.calls)
    assert sleeps == [hf.PAUSE, hf.PAUSE]
    assert [a["external_id"] for a in articles] == [it["paper"]["id"] for it in items]
    assert {a["hf_date"] for a in articles} == {"2026-11-24"}


def test_day_is_paginated(items, monkeypatch):
    monkeypatch.setattr(hf, "HF_PAGE_SIZE", 3)  # 4 papiers -> pages de 3 et 1
    api, sleeps = FakeApi(items), []
    assert len(hf.fetch_day(DAY, get=api, sleep=sleeps.append)) == 4
    assert [c["params"]["p"] for c in api.calls] == [0, 1]
    assert [c["params"]["limit"] for c in api.calls] == [3, 3]
    assert sleeps == [hf.PAUSE]


def test_pagination_stops_when_api_ignores_p(items, monkeypatch, capsys):
    monkeypatch.setattr(hf, "HF_PAGE_SIZE", 2)
    api = FakeApi(items, ignore_p=True)  # renvoie toujours les 2 premiers papiers
    assert len(hf.fetch_day(DAY, get=api, sleep=lambda s: None)) == 2
    assert len(api.calls) == 2
    assert "peut-être incomplète" in capsys.readouterr().err


def test_pagination_stops_on_4xx_after_first_page(items, monkeypatch, capsys):
    monkeypatch.setattr(hf, "HF_PAGE_SIZE", 2)
    api = FakeApi(items, later_status=400)
    assert len(hf.fetch_day(DAY, get=api, sleep=lambda s: None)) == 2
    assert "peut-être incomplète" in capsys.readouterr().err
    with pytest.raises(RuntimeError):  # sur la 1re page, une 4xx reste une erreur
        hf.fetch_day(DAY, get=FakeApi(items, statuses=[404]), sleep=lambda s: None)


def test_empty_page_after_full_page_is_a_normal_end(items, monkeypatch, capsys):
    monkeypatch.setattr(hf, "HF_PAGE_SIZE", 4)  # exactement 4 papiers : la page 1 est vide
    api = FakeApi(items)
    assert len(hf.fetch_day(DAY, get=api, sleep=lambda s: None)) == 4
    assert len(api.calls) == 2
    assert capsys.readouterr().err == ""


def test_papers_without_id_are_skipped(items, capsys):
    broken = copy.deepcopy(items[0])
    del broken["paper"]["id"]
    papers = hf.fetch_day(DAY, get=FakeApi([*items, broken]), sleep=lambda s: None)
    assert [hf.paper_id_of(p) for p in papers] == [it["paper"]["id"] for it in items]
    assert "sans id" in capsys.readouterr().err


def test_retries_on_network_error(items):
    api, sleeps = FakeApi(items, errors=[requests.ConnectionError("coupure")]), []
    assert len(hf.fetch_day(DAY, get=api, sleep=sleeps.append)) == 4
    assert sleeps == [hf.RETRY_WAIT]


def test_no_days_means_no_call(items):
    api = FakeApi(items)
    assert hf.fetch_huggingface([], get=api, sleep=lambda s: None) == []
    assert api.calls == []


# --- DAG : jours à collecter -----------------------------------------------------------------

def test_days_to_collect_catches_up_missed_days():
    lag = date(2026, 11, 26)
    assert hf.days_to_collect(None, lag) == [lag]                          # base vide
    assert hf.days_to_collect(lag - timedelta(days=1), lag) == [lag]       # cas normal
    assert hf.days_to_collect(lag, lag) == [lag]                           # déjà à jour
    assert hf.days_to_collect(lag + timedelta(days=2), lag) == [lag]       # collecte manuelle récente
    assert hf.days_to_collect(lag - timedelta(days=3), lag) == [           # 2 passages manqués
        lag - timedelta(days=2), lag - timedelta(days=1), lag]
    capped = hf.days_to_collect(lag - timedelta(days=60), lag)             # longue coupure
    assert len(capped) == hf.MAX_CATCHUP_DAYS and capped[-1] == lag


def test_last_collected_day():
    class Conn:
        def __init__(self, day):
            self.day = day

        def execute(self, sql, params):
            assert params == ["huggingface"]
            return self

        def fetchone(self):
            return {"day": self.day}

    assert hf.last_collected_day(Conn("2026-11-23")) == date(2026, 11, 23)
    assert hf.last_collected_day(Conn(None)) is None


def test_retries_on_rate_limit(items):
    api, sleeps = FakeApi(items, statuses=[429]), []
    assert len(hf.fetch_day(DAY, get=api, sleep=sleeps.append)) == 4
    assert sleeps == [hf.RETRY_WAIT]


def test_weekend_is_empty_not_an_error(items):
    saturday, monday = date(2026, 11, 21), date(2026, 11, 23)
    assert hf.fetch_huggingface([saturday], get=FakeApi(items), sleep=lambda s: None) == []
    assert not hf.is_suspicious_empty(saturday, [])
    assert hf.is_suspicious_empty(monday, [])


def test_default_day_is_j_minus_3_in_utc():
    paris = timezone(timedelta(hours=1))
    assert hf.default_day(datetime(2026, 11, 26, 1, 0, tzinfo=paris)) == date(2026, 11, 23)
    # 00:30 à Paris : encore le 25 en UTC
    assert hf.default_day(datetime(2026, 11, 26, 0, 30, tzinfo=paris)) == date(2026, 11, 22)


def test_days_between_is_inclusive():
    assert hf.days_between(date(2026, 6, 1), date(2026, 6, 3)) == [
        date(2026, 6, 1), date(2026, 6, 2), date(2026, 6, 3)]
    assert hf.days_between(DAY, DAY) == [DAY]
    with pytest.raises(ValueError):
        hf.days_between(DAY, DAY - timedelta(days=1))


def test_dry_run_lists_papers_by_votes(items):
    articles = [hf.to_article(it, DAY) for it in items]
    random.Random(0).shuffle(articles)
    lines = hf.ranked_lines(articles, threshold=50)
    votes = [int(line.split()[0]) for line in lines]
    assert votes == sorted(votes, reverse=True) == [194, 135, 42, 0]
    assert ["✓" in line for line in lines] == [True, True, False, False]


def test_main_dry_run_on_a_weekend(items, monkeypatch, capsys):
    monkeypatch.setattr(hf.requests, "get", FakeApi(items))
    monkeypatch.setattr(sys, "argv", ["huggingface", "--dry-run", "--date", "2026-11-21"])
    hf.main()
    out = capsys.readouterr().out
    assert "2026-11-21 (sam) : 0 papiers" in out
    assert "rien n'a été écrit" in out


def test_main_rejects_since_after_default_until(monkeypatch, capsys):
    future = hf.default_day() + timedelta(days=2)
    monkeypatch.setattr(sys, "argv", ["huggingface", "--dry-run", "--since", future.isoformat()])
    with pytest.raises(SystemExit):
        hf.main()
    assert "est après J-3" in capsys.readouterr().err


# --- Nettoyage : règles de sélection ---------------------------------------------------------

def test_selection_issues():
    hf_ids = {"2611.29897"}
    votes = clean.votes_reason(50)
    assert clean.selection_issues("huggingface", "2611.29897", 194, hf_ids) == []
    assert clean.selection_issues("huggingface", "2611.00002", 50, hf_ids) == []
    assert clean.selection_issues("huggingface", "2611.00002", 49, hf_ids) == [votes]
    assert clean.selection_issues("huggingface", "2611.00002", None, hf_ids) == [votes]
    venue = "Accepted at NeurIPS 2026"
    assert clean.selection_issues("arxiv", "2611.29897", None, hf_ids, venue) == [clean.DUPLICATE_REASON]
    assert clean.selection_issues("arxiv", "2611.00001", None, hf_ids, venue) == []
    assert clean.selection_issues("hackernews", "2611.29897", None, hf_ids) == []


def test_arxiv_signal():
    hf_ids, no_signal = set(), [clean.NO_SIGNAL_REASON]
    assert clean.selection_issues("arxiv", "2611.00001", None, hf_ids) == no_signal
    assert clean.selection_issues("arxiv", "2611.00001", None, hf_ids, "12 pages, 4 figures",
                                  "We propose a method.") == no_signal
    assert clean.selection_issues("arxiv", "2611.00001", None, hf_ids, "EMNLP 2026 Findings") == []
    assert clean.selection_issues("arxiv", "2611.00001", None, hf_ids, None,
                                  "Code: https://github.com/org/repo") == []
    assert not clean.arxiv_has_signal("Oracle-based approach", "")  # « acl » dans un mot : ignoré


# --- Nettoyage : process() sur une fausse base -----------------------------------------------

LONG = "We study a method for large language models and evaluate it on many benchmarks. " * 3


def raw(id_, source, external_id, **payload):
    return {"id": id_, "source": source, "external_id": external_id,
            "payload": {"external_id": external_id, "title": f"Paper {external_id}",
                        "content": LONG, "url": "https://example.org", **payload}}


class FakeResult:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return self.rows


class FakeCursor:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def executemany(self, sql, params):
        self.db.upserts.extend(params)
        for p in params:  # upsert : une ligne par raw_id
            if p["raw_id"] not in self.db.articles.values():
                self.db.articles[max(self.db.articles, default=0) + 1] = p["raw_id"]


class FakeDb:
    """Imite les requêtes de processing/clean.py sur des listes en mémoire, en appliquant les
    écritures (upserts, suppressions) à `articles` : {id de l'article: raw_id}."""

    def __init__(self, raws, articles=()):
        self.raws, self.articles = raws, dict(articles)
        self.upserts, self.deleted = [], []

    def execute(self, sql, params=None):
        sql = " ".join(sql.split())
        by_id = {r["id"]: r for r in self.raws}
        if sql.startswith("SELECT external_id FROM raw_articles"):
            rows = [{"external_id": r["external_id"]} for r in self.raws if r["source"] == params[0]]
        elif "LEFT JOIN articles" in sql:
            done = set(self.articles.values())
            rows = [r for r in self.raws if "a.id IS NULL" not in sql or r["id"] not in done]
            if "r.source = %s" in sql:
                rows = [r for r in rows if r["source"] == params[-1]]
        elif sql.startswith("SELECT a.id, a.title"):
            rows = [{"id": a_id, "title": by_id[raw_id]["payload"]["title"],
                     "source": by_id[raw_id]["source"], "external_id": by_id[raw_id]["external_id"],
                     "upvotes": by_id[raw_id]["payload"].get("upvotes"),
                     "comment": by_id[raw_id]["payload"].get("comment"),
                     "content": by_id[raw_id]["payload"].get("content")}
                    for a_id, raw_id in self.articles.items()]
        elif sql.startswith("DELETE FROM articles"):
            self.deleted.extend(params[0])
            for a_id in params[0]:
                del self.articles[a_id]  # KeyError si la ligne n'existe pas (ou plus)
            rows = []
        else:
            raise AssertionError(f"requête inattendue : {sql}")
        return FakeResult(rows)

    def cursor(self):
        return FakeCursor(self)


VENUE = "Accepted at NeurIPS 2026"  # signal de qualité arXiv (arxiv_has_signal)


def mixed_db():
    return FakeDb([
        raw(1, "arxiv", "2611.00001", comment=VENUE),                   # arXiv seul : gardé
        raw(2, "arxiv", "2611.29897", comment=VENUE),                   # aussi sur HF : écarté
        raw(3, "huggingface", "2611.29897", upvotes=194),               # gardé
        raw(4, "huggingface", "2611.00002", upvotes=31),                # sous le seuil
        raw(5, "huggingface", "2611.00003", upvotes=80, content="court"),  # refus qualité
    ], articles=[(100, 2)])  # le papier arXiv 2 était publié avant l'arrivée de sa version HF


def test_process_selects_and_removes_arxiv_duplicate():
    db = mixed_db()
    report = clean.process(db, reprocess_all=True)
    assert [w["raw_id"] for w in db.upserts] == [1, 3]
    assert dict(report["rejected"]) == {
        "Paper 2611.29897": [clean.DUPLICATE_REASON],
        "Paper 2611.00002": [clean.votes_reason(50)],
        "Paper 2611.00003": ["contenu trop court (<100 caractères)"],
    }
    assert report["removed"] == [("Paper 2611.29897", [clean.DUPLICATE_REASON])]
    assert db.deleted == [100]
    assert sorted(db.articles.values()) == [1, 3]  # les lignes écrites ne sont pas retirées
    # second passage : mêmes comptes, plus rien à retirer
    again = clean.process(db, reprocess_all=True)
    assert (again["examined"], len(again["rejected"]), again["removed"]) == (5, 3, [])


def test_hf_run_also_removes_arxiv_duplicates():
    """Le DAG HF nettoie seulement la source huggingface, mais retire quand même le doublon arXiv."""
    db = mixed_db()
    report = clean.process(db, source="huggingface")
    assert report["examined"] == 3
    assert [w["raw_id"] for w in db.upserts] == [3]
    assert db.deleted == [100]
    assert sorted(db.articles.values()) == [3]


def test_dry_run_writes_and_removes_nothing():
    db = mixed_db()
    report = clean.process(db, reprocess_all=True, dry_run=True)
    assert db.upserts == [] and db.deleted == []
    assert len(report["removed"]) == 1


def test_other_sources_keep_their_behaviour():
    db = FakeDb([raw(1, "arxiv", "2611.00001", comment=VENUE),
                 raw(2, "arxiv", "2611.00002", comment=VENUE, content="court")])
    report = clean.process(db)
    expected = clean.clean_article(db.raws[0]["payload"])
    assert db.upserts == [{"raw_id": 1, **{k: expected[k] for k in clean.ARTICLE_COLUMNS}}]
    assert report["rejected"] == [("Paper 2611.00002", ["contenu trop court (<100 caractères)"])]
    assert report["removed"] == [] and db.deleted == []


def test_arxiv_without_signal_is_rejected_and_removed():
    """Un papier arXiv sans conférence ni GitHub n'entre pas, et sort d'articles s'il y était."""
    db = FakeDb([raw(1, "arxiv", "2611.00001"),
                 raw(2, "arxiv", "2611.00002", comment=VENUE)], articles=[(300, 1)])
    report = clean.process(db, reprocess_all=True)
    assert [w["raw_id"] for w in db.upserts] == [2]
    assert report["removed"] == [("Paper 2611.00001", [clean.NO_SIGNAL_REASON])]
    assert db.deleted == [300]


def test_raised_threshold_removes_published_papers(monkeypatch):
    db = FakeDb([raw(3, "huggingface", "2611.29897", upvotes=194)], articles=[(200, 3)])
    monkeypatch.setitem(clean.MIN_UPVOTES, "huggingface", 200)
    report = clean.process(db)
    assert report["removed"] == [("Paper 2611.29897", [clean.votes_reason(200)])]
    assert db.deleted == [200]


def test_report_helpers():
    rejected = [("a", [clean.votes_reason(50)]), ("b", [clean.votes_reason(50)]),
                ("c", [clean.DUPLICATE_REASON])]
    assert clean.rejection_counts(rejected) == {clean.votes_reason(50): 2, clean.DUPLICATE_REASON: 1}
    assert clean.notable_rejections(rejected) == [("c", [clean.DUPLICATE_REASON])]
