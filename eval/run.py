"""Évaluation hors ligne : les questions de golden_dataset.json passent par le vrai code du chat,
puis le run va dans MLflow (réglages et moyennes dans Neon, tableau dans data/mlflow/artifacts/).
Les périodes (« la semaine dernière »…) se comptent depuis la reference_date du jeu, pas depuis
aujourd'hui ; la recherche seule utilise la traduction figée de chaque question (search_en).
    python -m eval.run [--retrieval-only] [--limit 8] [--min-similarity 0.45] [--run-name nom]
    python -m eval.run --ui            # comparer les runs : http://localhost:8920
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import mlflow
import pandas as pd

from eval.answer import answer_checks
from eval.retrieval import retrieval_scores
from processing.embed import MODEL_NAME
from rag import answer as chat
from rag import translate
from rag.period import find_period
from rag.retrieval import retrieve_articles

DATASET = Path(__file__).with_name("golden_dataset.json")
ARTIFACTS = Path(__file__).resolve().parent.parent / "data" / "mlflow" / "artifacts"
EXPERIMENT = "chat-eval"
UI_PORT = 8920
# Moyennes enregistrées : nom dans MLflow → colonne du tableau question par question
METRICS = {"hit_rate": "found", "mrr": "reciprocal_rank", "blocked_rate": "blocked",
           "limite_sources": "n_sources", "expected_cited_rate": "expected_cited",
           "valid_citations_rate": "citations_valid", "short_rate": "short_enough",
           "no_source_rate": "no_source", "mean_seconds": "seconds",
           "period_detected_rate": "period_detected", "period_hit_rate": "period_found",
           "period_blocked_rate": "period_blocked"}


def tracking_uri(database_url):
    """Adresse de MLflow, tirée de DATABASE_URL. Elle contient le mot de passe : ne pas l'afficher."""
    # Pilote psycopg 3, celui du projet
    uri = database_url.replace("postgresql://", "postgresql+psycopg://", 1)
    # Hôte direct : le pooler de Neon ne transmet pas l'option de schéma
    uri = uri.replace("-pooler.", ".", 1)
    # Toutes les tables de MLflow vont dans le schéma mlflow, jamais dans public
    separator = "&" if "?" in uri else "?"
    return uri + separator + "options=-csearch_path%3Dmlflow"


def ids_of(articles):
    """Les ids des articles, dans l'ordre."""
    ids = []
    for article in articles:
        ids.append(article["id"])
    return ids


def evaluate(question, args, max_id, now):
    """Fait passer une question par le chat et renvoie sa ligne du tableau."""
    row = {"id": question["id"], "type": question["type"], "question": question["question"],
           "expected_ids": question["expected_ids"], "cost": 0.0}

    # Période repérée dans la question, comme le fait le chat (gratuit)
    period = find_period(question["question"])
    row["period"] = period

    # Recherche seule : la traduction figée du jeu, donc gratuit et identique d'un run à l'autre
    if args.retrieval_only:
        min_days, days = period or (None, None)
        articles = retrieve_articles(question["search_en"], limit=args.limit,
                                     min_similarity=args.min_similarity, days=days,
                                     min_days=min_days, max_id=max_id, now=now)
        row["found_ids"] = ids_of(articles)
        row.update(retrieval_scores(question, row["found_ids"], period))
        return row

    # Run complet : le vrai chat (traduction en direct, recherche, Qwen), chronométré
    start = time.perf_counter()
    result = chat.answer(question["question"], limit=args.limit,
                         min_similarity=args.min_similarity, max_id=max_id, now=now)
    row["seconds"] = time.perf_counter() - start
    row["cost"] = result["cost"]
    row["answer"] = result["answer"]

    # Sources trouvées = celles données à Qwen, citées ou non, dans l'ordre de la recherche (n)
    sources = sorted(result["sources"] + result["other_sources"], key=lambda source: source["n"])
    row["found_ids"] = ids_of(sources)
    row["cited_ids"] = ids_of(result["sources"])
    row.update(retrieval_scores(question, row["found_ids"], period))
    row.update(answer_checks(question, result["answer"], row["cited_ids"], len(sources)))
    return row


def main():
    parser = argparse.ArgumentParser(description="Évaluation hors ligne du chat")
    parser.add_argument("--limit", type=int, default=chat.LIMIT, help="nombre de sources")
    parser.add_argument("--min-similarity", type=float, default=chat.MIN_SIMILARITY, help="seuil")
    parser.add_argument("--retrieval-only", action="store_true", help="recherche seule, gratuite")
    parser.add_argument("--run-name", help="nom du run dans MLflow")
    parser.add_argument("--ui", action="store_true", help="ouvre l'interface de MLflow")
    args = parser.parse_args()
    uri = tracking_uri(os.environ["DATABASE_URL"])  # .env chargé par core.db

    # Interface : l'adresse (avec le mot de passe) passe par une variable, jamais à l'écran
    if args.ui:
        os.environ["MLFLOW_BACKEND_STORE_URI"] = uri
        subprocess.run([sys.executable, "-m", "mlflow", "ui", "--port", str(UI_PORT)], check=False)
        return

    # MLflow d'abord : en cas d'erreur, on s'arrête avant le moindre appel payant
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACTS.as_uri())
    mlflow.set_experiment(EXPERIMENT)

    # Jeu de questions (UTF-8 sur tous les systèmes) et nombre de questions par type
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    questions = pd.DataFrame(dataset["questions"])
    print(questions["type"].value_counts().to_dict())
    # Le jeu comme dataset MLflow, préparé avant les appels payants. Empreinte du fichier entier :
    # celle de MLflow ignore les colonnes de listes, donc les réponses attendues (expected_ids)
    golden = mlflow.data.from_pandas(questions, name=f"golden-v{dataset['version']}",
                                     source="eval/golden_dataset.json",
                                     digest=hashlib.sha256(DATASET.read_bytes()).hexdigest()[:8])

    # Chaque question passe par le chat, sur le corpus coupé à max_article_id, à la date du jeu
    rows = []
    for question in dataset["questions"]:
        row = evaluate(question, args, dataset["max_article_id"], dataset["reference_date"])
        print(row["id"], row["found_ids"])
        rows.append(row)

    # Moyennes : pandas ignore les questions qui n'ont pas la colonne (ex. found hors sujet)
    table = pd.DataFrame(rows)
    metrics = {"total_cost": table["cost"].sum()}
    for name, column in METRICS.items():
        if column in table:
            metrics[name] = table[column].astype(float).mean()

    # Enregistrement du run : réglages, moyennes, tableau question par question.
    # L'empreinte de la consigne de traduction signale quand les search_en du jeu sont à refaire
    params = {"limit": args.limit, "min_similarity": args.min_similarity,
              "embedding_model": MODEL_NAME, "chat_model": chat.MODEL,
              "prompt_sha256": hashlib.sha256(chat.PROMPT.encode()).hexdigest(),
              "translation_prompt_sha256": hashlib.sha256(translate.PROMPT.encode()).hexdigest(),
              "dataset_version": dataset["version"], "max_article_id": dataset["max_article_id"],
              "reference_date": dataset["reference_date"],
              "n_questions": len(dataset["questions"]), "retrieval_only": args.retrieval_only}
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_table(table, "questions.json")
        # Le jeu de questions : un dataset dans les entrées du run, et le fichier joint au run
        mlflow.log_input(golden, context="evaluation")
        mlflow.log_artifact(str(DATASET))
        # Le texte des consignes données au LLM : les empreintes disent qu'elles ont changé, pas comment
        mlflow.log_text(chat.PROMPT, "answer_prompt.txt")
        mlflow.log_text(translate.PROMPT, "translation_prompt.txt")
    print(pd.Series(metrics).round(4).to_string())


if __name__ == "__main__":
    main()
