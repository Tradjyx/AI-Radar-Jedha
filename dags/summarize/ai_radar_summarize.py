"""DAG de fiches en français : après chaque nettoyage Hugging Face, résume les nouveaux articles.

    summarize : processing.summarize.process     titre + abstract -> articles.summary (LLM via OpenRouter)

Déclenchement : pas d'horaire. Le DAG part quand la tâche `clean` du DAG ai_radar_huggingface
réussit, car elle déclare en sortie le Dataset ARTICLES (même URI des deux côtés). Il ne résume
que SOURCES : les papiers arXiv attendent une décision d'équipe.

Un article en échec (fiche hors gabarit deux fois, erreur passagère) ne fait pas échouer le run :
il est compté dans le journal, garde un summary vide (le front affiche l'abstract) et sera retenté
au passage suivant. Le run échoue seulement si aucun article n'a abouti (clé absente ou refusée,
crédit épuisé, service en panne) ; Airflow le relance alors deux fois.

À la main, depuis la racine du projet :
    python -m processing.summarize --dry-run     # combien d'articles à résumer, sans appel
    python -m processing.summarize               # les résumer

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
SOURCES = ["huggingface"]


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
        """Écrit les fiches manquantes des sources de SOURCES et affiche le bilan (coût compris)."""
        from core.db import get_connection
        from processing.summarize import process, report_lines

        totals = {"selected": 0, "attempted": 0, "ok": 0, "written": 0, "failures": 0, "cost": 0.0}
        with get_connection() as conn:
            for source in SOURCES:
                report = process(conn, source=source)
                for line in report_lines(report):
                    print(f"[{source}] {line}")
                for key in totals:
                    totals[key] += len(report[key]) if key == "failures" else report[key]
        if totals["attempted"] and not totals["ok"]:
            raise RuntimeError("Aucune fiche n'a abouti : vérifier OPENROUTER_API_KEY, SUMMARY_MODEL "
                               "ou l'état d'OpenRouter")
        return totals

    summarize()


ai_radar_summarize()
