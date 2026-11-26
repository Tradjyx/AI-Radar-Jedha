"""DAG quotidien Hugging Face : collecte (J-3) -> stockage brut -> nettoyage -> embeddings (Neon).

    collect : ingestion.huggingface.fetch_huggingface  Daily Papers du jour J-3 (votes mûrs)
    store   : core.db.insert_raw_articles              écrit dans raw_articles
    clean   : processing.clean.process                 garde les papiers d'au moins MIN_UPVOTES votes,
                                                       retire d'articles leurs doublons arXiv
    embed   : processing.embed.process                 calcule articles.embedding (pgvector)

Chaque étape peut être relancée sans créer de doublons (voir le DAG arXiv).

Différence avec le DAG arXiv : un jour vide n'est pas une erreur, Hugging Face ne publie rien
le week-end. Un jour de semaine vide est seulement signalé dans le journal de `collect`.

Rattraper un jour manqué (depuis la racine du projet) :
    python -m ingestion.huggingface --date AAAA-MM-JJ
Le nettoyage et les embeddings suivront au prochain passage du DAG (ou tout de suite avec
`python -m processing.clean --source huggingface` puis `python -m processing.embed`).

Prérequis côté Airflow : ceux du DAG arXiv (projet monté, requirements.txt installé dans
l'image, DATABASE_URL). La tâche embed a besoin de sentence-transformers dans l'image.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

try:
    from airflow.sdk import dag, task  # Airflow 3.x
except ImportError:
    from airflow.decorators import dag, task  # Airflow 2.x

# Airflow n'ajoute que dags/ au chemin d'import : on ajoute la racine du projet
# (dags/huggingface/ -> dags/ -> racine) pour trouver core/, ingestion/ et processing/.
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

SOURCE = "huggingface"


@dag(
    dag_id="ai_radar_huggingface",
    description="Collecte Hugging Face (J-3), stockage brut, sélection par votes et embeddings dans Neon",
    schedule=timedelta(hours=24),
    start_date=datetime(2026, 11, 26),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["ai-radar", SOURCE],
)
def ai_radar_huggingface():
    # Imports du projet dans les tâches, comme le DAG arXiv : chargement rapide du DAG.

    @task
    def collect():
        """Appelle l'API Hugging Face pour le jour J-3 et renvoie les papiers bruts."""
        from ingestion.huggingface import (
            default_day,
            fetch_huggingface,
            is_suspicious_empty,
        )

        day = default_day()
        articles = fetch_huggingface([day])
        print(f"{len(articles)} papiers récupérés pour le {day}")
        if is_suspicious_empty(day, articles):
            print(f"⚠ Aucun papier un jour de semaine ({day}) : vérifier sur huggingface.co/papers, "
                  f"puis rattraper avec `python -m ingestion.huggingface --date {day}`")
        return articles

    @task
    def store(articles):
        """Écrit les papiers bruts dans raw_articles (rien à faire un jour vide)."""
        if not articles:
            print("Jour vide : rien à écrire")
            return 0
        from core.db import insert_raw_articles

        inserted = insert_raw_articles(SOURCE, articles)
        print(f"{inserted} nouveaux bruts en base, {len(articles) - inserted} ignorés")
        return inserted

    @task
    def clean():
        """Sélectionne et nettoie les bruts HF pas encore traités, retire les doublons arXiv."""
        from core.db import get_connection
        from processing.clean import notable_rejections, process, rejection_counts

        with get_connection() as conn:
            report = process(conn, source=SOURCE)
        print(f"{report['examined']} bruts examinés, {report['written']} écrits, "
              f"{len(report['rejected'])} rejetés, {len(report['removed'])} retirés d'articles")
        for reason, n in rejection_counts(report["rejected"]).items():
            print(f"  refus : {reason} -> {n}")
        for title, issues in notable_rejections(report["rejected"])[:10]:
            print(f"  rejeté : {title} -> {', '.join(issues)}")
        for title, issues in report["removed"][:10]:
            print(f"  retiré : {title} -> {', '.join(issues)}")
        return {"examined": report["examined"], "written": report["written"],
                "rejected": len(report["rejected"]), "removed": len(report["removed"])}

    @task
    def embed():
        """Calcule les embeddings des articles qui n'en ont pas encore (articles.embedding)."""
        from core.db import get_connection
        from processing.embed import process

        with get_connection() as conn:
            report = process(conn)
        print(f"{report['examined']} articles à encoder, {report['written']} embeddings écrits")
        return report

    store(collect()) >> clean() >> embed()


ai_radar_huggingface()
