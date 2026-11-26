"""DAG quotidien arXiv : collecte -> stockage brut (Neon) -> nettoyage (Neon) -> embeddings (Neon).

    collect : ingestion.arxiv.fetch_arxiv      appelle l'API arXiv
    store   : core.db.insert_raw_articles      écrit dans raw_articles
    clean   : processing.clean.process         lit raw_articles, écrit dans articles
    embed   : processing.embed.process         calcule articles.embedding (pgvector)

Chaque étape peut être relancée sans créer de doublons : raw_articles est dédoublonnée
par (source, external_id), articles par raw_id, et embed ne calcule que les articles qui
n'ont pas encore d'embedding.

Prérequis côté Airflow : le projet entier monté (pas seulement dags/), les paquets de
requirements.txt installés, et DATABASE_URL dans l'environnement ou dans le .env du projet.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

try:
    from airflow.sdk import dag, task  # Airflow 3.x
except ImportError:
    from airflow.decorators import dag, task  # Airflow 2.x

# Airflow n'ajoute que dags/ au chemin d'import : on ajoute la racine du projet (dags/arxiv/ -> dags/ -> racine) pour
# trouver core/, ingestion/ et processing/.
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

SOURCE = "arxiv"
CATEGORIES = ["cs.AI", "cs.CL"]
# Fenêtre plus large que la fréquence du DAG : l'index arXiv a du retard, surtout le week-end.
# Les papiers déjà en base sont ignorés à l'insertion.
DAYS = 3
MAX_RESULTS = 1000


@dag(
    dag_id="ai_radar_arxiv",
    description="Collecte arXiv, stockage brut, nettoyage et embeddings dans Neon",
    schedule=timedelta(hours=24),
    start_date=datetime(2026, 11, 24),
    catchup=False,
    max_active_runs=1,  # jamais deux collectes en même temps (limite de débit arXiv)
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["ai-radar", SOURCE],
)
def ai_radar_arxiv():
    # Les imports du projet sont dans les tâches : le DAG reste rapide à charger, et une dépendance manquante fait échouer la tâche concernée avec un message clair.

    @task
    def collect():
        """Appelle l'API arXiv et renvoie la liste des papiers bruts."""
        from ingestion.arxiv import fetch_arxiv

        articles = fetch_arxiv(CATEGORIES, days=DAYS, max_results=MAX_RESULTS)
        # L'API arXiv renvoie parfois une page vide par erreur : on échoue pour que Airflow réessaie, plutôt que de valider une collecte vide.
        if not articles:
            raise RuntimeError(f"Aucun papier arXiv sur {DAYS} jours : collecte à relancer")
        print(f"{len(articles)} papiers récupérés")
        return articles

    @task
    def store(articles):
        """Écrit les papiers bruts dans raw_articles."""
        from core.db import insert_raw_articles

        inserted = insert_raw_articles(SOURCE, articles)
        print(f"{inserted} nouveaux bruts en base, {len(articles) - inserted} ignorés")
        return inserted

    @task
    def clean():
        """Nettoie les bruts pas encore traités et les écrit dans articles."""
        from core.db import get_connection
        from processing.clean import process

        with get_connection() as conn:
            report = process(conn, source=SOURCE)
        print(f"{report['examined']} bruts examinés, {report['written']} écrits, "
              f"{len(report['rejected'])} rejetés")
        for title, issues in report["rejected"][:10]:
            print(f"  rejeté : {title} -> {', '.join(issues)}")
        return {"examined": report["examined"], "written": report["written"],
                "rejected": len(report["rejected"])}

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


ai_radar_arxiv()
