"""Évaluation hors ligne : les questions de golden_dataset.json passent par le vrai code du chat,
puis le run va dans MLflow (réglages et moyennes dans Neon, tableau dans data/mlflow/artifacts/).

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
from rag.retrieval import retrieve_articles

DATASET = Path(__file__).with_name("golden_dataset.json")
ARTIFACTS = Path(__file__).resolve().parent.parent / "data" / "mlflow" / "artifacts"
EXPERIMENT = "chat-eval"
UI_PORT = 8920
# Moyennes enregistrées : nom dans MLflow → colonne du tableau question par question
METRICS = {"hit_rate": "found", "mrr": "reciprocal_rank", "blocked_rate": "blocked",
           "limite_sources": "n_sources", "expected_cited_rate": "expected_cited",
           "valid_citations_rate": "citations_valid", "short_rate": "short_enough",
           "no_source_rate": "no_source", "mean_seconds": "seconds"}


def tracking_uri(database_url):
    """Adresse de MLflow, tirée de DATABASE_URL. Elle contient le mot de passe : ne pas l'afficher."""
    # Pilote psycopg 3, celui du projet
    uri = database_url.replace("postgresql://", "postgresql+psycopg://", 1)
    # Hôte direct : le pooler de Neon ne transmet pas l'option de schéma
    uri = uri.replace("-pooler.", ".", 1)
    # Toutes les tables de MLflow vont dans le schéma mlflow, jamais dans public
    separator = "&" if "?" in uri else "?"
    return uri + separator + "options=-csearch_path%3Dmlflow"


def evaluate(question, args, max_id):
    """Fait passer une question par le chat et renvoie sa ligne du tableau."""
    row = {"id": question["id"], "type": question["type"], "question": question["question"],
           "expected_ids": question["expected_ids"], "cost": 0.0}

    # Recherche : toutes les sources trouvées, dans l'ordre (gratuit)
    articles = retrieve_articles(question["question"], limit=args.limit,
                                 min_similarity=args.min_similarity, max_id=max_id)
    found_ids = []
    for article in articles:
        found_ids.append(article["id"])
    row["found_ids"] = found_ids
    row.update(retrieval_scores(question, found_ids))
    if args.retrieval_only:
        return row

    # Réponse : le vrai chat, chronométré. answer() refait la même recherche, puis appelle Qwen
    start = time.perf_counter()
    result = chat.answer(question["question"], limit=args.limit,
                         min_similarity=args.min_similarity, max_id=max_id)
    row["seconds"] = time.perf_counter() - start
    row["cost"] = result["cost"]
    row["answer"] = result["answer"]

    # Sources citées dans la réponse : leurs ids
    cited_ids = []
    for source in result["sources"]:
        cited_ids.append(source["id"])
    row["cited_ids"] = cited_ids
    row.update(answer_checks(question, result["answer"], cited_ids, len(found_ids)))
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

    # Jeu de questions et nombre de questions par type
    dataset = json.loads(DATASET.read_text())
    print(pd.DataFrame(dataset["questions"])["type"].value_counts().to_dict())

    # Chaque question passe par le chat, sur le corpus coupé à max_article_id
    rows = []
    for question in dataset["questions"]:
        row = evaluate(question, args, dataset["max_article_id"])
        print(row["id"], row["found_ids"])
        rows.append(row)

    # Moyennes : pandas ignore les questions qui n'ont pas la colonne (ex. found hors sujet)
    table = pd.DataFrame(rows)
    metrics = {"total_cost": table["cost"].sum()}
    for name, column in METRICS.items():
        if column in table:
            metrics[name] = table[column].astype(float).mean()

    # Enregistrement du run : réglages, moyennes, tableau question par question
    params = {"limit": args.limit, "min_similarity": args.min_similarity,
              "embedding_model": MODEL_NAME, "chat_model": chat.MODEL,
              "prompt_sha256": hashlib.sha256(chat.PROMPT.encode()).hexdigest(),
              "dataset_version": dataset["version"], "max_article_id": dataset["max_article_id"],
              "n_questions": len(dataset["questions"]), "retrieval_only": args.retrieval_only}
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_table(table, "questions.json")
    print(pd.Series(metrics).round(4).to_string())


if __name__ == "__main__":
    main()
