"""DAG quotidien Hugging Face : collecte (J-3) -> stockage brut -> nettoyage -> embeddings (Neon).

    collect : ingestion.huggingface.iter_days          Daily Papers jusqu'à J-3 (votes mûrs)
    store   : core.db.insert_raw_articles              écrit dans raw_articles
    clean   : processing.clean.process                 garde les papiers d'au moins MIN_UPVOTES votes,
                                                       retire d'articles leurs doublons arXiv
    embed   : processing.embed.process                 calcule articles.embedding (pgvector)

Chaque étape peut être relancée sans créer de doublons (voir le DAG arXiv).

Jours collectés : du lendemain du dernier jour HF en base jusqu'à J-3, soit J-3 seul en temps
normal. Un passage manqué (Airflow éteint) est rattrapé au suivant, dans la limite de
MAX_CATCHUP_DAYS jours. Un jour vide est relu aux passages suivants, tant qu'aucun jour plus
récent n'est en base.

Différence avec le DAG arXiv : un jour vide n'est pas une erreur, Hugging Face ne publie rien
le week-end. Un jour de semaine vide est seulement signalé dans le journal de `collect`.

Rattraper à la main (depuis la racine du projet), par exemple après une longue coupure :
    python -m ingestion.huggingface --date AAAA-MM-JJ       # ou --since AAAA-MM-JJ (jusqu'à J-3)
Le nettoyage et les embeddings suivront au prochain passage du DAG (ou tout de suite avec
`python -m processing.clean --source huggingface` puis `python -m processing.embed`).

Prérequis côté Airflow : ceux du DAG arXiv (projet monté, requirements.txt installé dans
l'image, DATABASE_URL). La tâche embed a besoin de sentence-transformers dans l'image.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

try:
    from airflow.sdk import Asset as Dataset, dag, task  # Airflow 3.x
except ImportError:
    from airflow.datasets import Dataset  # Airflow 2.x
    from airflow.decorators import dag, task  # Airflow 2.x

# Airflow n'ajoute que dags/ au chemin d'import : on ajoute la racine du projet
# (dags/huggingface/ -> dags/ -> racine) pour trouver core/, ingestion/ et processing/.
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

SOURCE = "huggingface"
# Déclenche dags/summarize/ai_radar_summarize.py quand clean réussit (même URI là-bas)
ARTICLES = Dataset("neon://articles")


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
        """Appelle l'API Hugging Face pour les jours à collecter et renvoie les papiers bruts."""
        from core.db import get_connection
        from ingestion.huggingface import (
            MAX_CATCHUP_DAYS,
            days_to_collect,
            is_suspicious_empty,
            iter_days,
            last_collected_day,
        )

        with get_connection() as conn:
            last = last_collected_day(conn)
        days = days_to_collect(last)
        if last and days[0] > last + timedelta(days=1):
            gap_start, gap_end = last + timedelta(days=1), days[0] - timedelta(days=1)
            print(f"⚠ Plus de {MAX_CATCHUP_DAYS} jours de retard : du {gap_start} au {gap_end}, "
                  f"rattraper avec `python -m ingestion.huggingface --since {gap_start} "
                  f"--until {gap_end}`")
        articles = []
        for day, day_articles in iter_days(days):
            print(f"{day} : {len(day_articles)} papiers récupérés")
            if is_suspicious_empty(day, day_articles):
                print(f"⚠ Aucun papier un jour de semaine ({day}) : vérifier sur huggingface.co/papers ; "
                      f"rattrapage : `python -m ingestion.huggingface --date {day}`")
            articles.extend(day_articles)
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

    @task(outlets=[ARTICLES])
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
