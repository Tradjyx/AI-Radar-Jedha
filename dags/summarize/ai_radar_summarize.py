"""DAG de fiches en français : après chaque nettoyage Hugging Face, résume les nouveaux articles.

    summarize : processing.summarize.summarize     titre + abstract -> articles.summary (LLM via OpenRouter)

Déclenchement : pas d'horaire. Le DAG part quand la tâche `clean` du DAG ai_radar_huggingface
réussit, car elle déclare en sortie le Dataset ARTICLES (même URI des deux côtés). Il ne résume
que les papiers Hugging Face : arXiv attend une décision d'équipe.

Une fiche hors format deux fois ne fait pas échouer le run : l'article garde l'abstract dans le
fil et sera retenté au passage suivant. Une erreur d'OpenRouter (clé refusée, service en panne)
fait échouer la tâche, qu'Airflow relance deux fois ; les fiches étant écrites une à une, une
relance reprend là où on s'était arrêté.

À la main, depuis la racine du projet : python -m processing.summarize

Prérequis côté Airflow : ceux du DAG arXiv (projet monté, requirements.txt, DATABASE_URL), plus
OPENROUTER_API_KEY dans le .env (SUMMARY_MODEL pour changer de modèle).
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

try:
    from airflow.sdk import Asset as Dataset, dag, task  # Airflow 3.x (les Datasets y sont des Assets)
except ImportError:
    from airflow.datasets import Dataset  # Airflow 2.x
    from airflow.decorators import dag, task

# Airflow n'ajoute que dags/ au chemin d'import : on ajoute la racine du projet
# (dags/summarize/ -> dags/ -> racine) pour trouver core/ et processing/.
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Mis à jour par la tâche clean de dags/huggingface/ai_radar_huggingface.py (même URI là-bas)
ARTICLES = Dataset("neon://articles")
SOURCE = "huggingface"


@dag(
    dag_id="ai_radar_summarize",
    description="Fiches de deux phrases en français (LLM via OpenRouter) pour les nouveaux articles",
    schedule=[ARTICLES],
    start_date=datetime(2026, 11, 26),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["ai-radar", "resumes"],
)
def ai_radar_summarize():
    # Imports du projet dans la tâche, comme les autres DAGs : chargement rapide du DAG.

    @task
    def summarize():
        """Écrit les fiches manquantes des papiers HF et affiche le bilan (coût compris)."""
        from core.db import get_connection
        from processing.summarize import summarize as write_fiches

        with get_connection() as conn:
            report = write_fiches(conn, source=SOURCE)
        print(f"{report['articles']} articles, {report['written']} fiches écrites, "
              f"{len(report['rejected'])} hors format, coût {report['cost']:.4f} $")
        for title in report["rejected"]:
            print("  ✗", title[:80])
        return report

    summarize()


ai_radar_summarize()
