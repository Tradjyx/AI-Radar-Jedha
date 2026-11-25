"""Accès à la base PostgreSQL partagée (Neon).

Le schéma de référence est db/schema.sql :
- raw_articles : ce que renvoie chaque source, tel quel (payload JSONB), dédoublonné
  par (source, external_id) ;
- articles : la version nettoyée et structurée, une ligne par raw_article (raw_id).

Utilisation :
    from core.db import get_connection, init_db, insert_raw_articles

Lancement direct (vérifie la connexion et liste les tables) :
    python -m core.db

La connexion se lit dans la variable DATABASE_URL du fichier .env.
"""
import json
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

load_dotenv()

SCHEMA_FILE = Path(__file__).resolve().parent.parent / "db" / "schema.sql"


def get_connection():
    """Ouvre une connexion ; à utiliser avec `with get_connection() as conn:`."""
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL est absente : ajoutez-la dans le fichier .env")
    return psycopg.connect(url, row_factory=dict_row) #crée la conn (connection à la DB Neon) et retourne un objet conn (connection object)


def init_db(conn=None):
    """Applique db/schema.sql (tables créées seulement si elles n'existent pas)."""
    sql = SCHEMA_FILE.read_text()
    if conn is not None:
        conn.execute(sql)
        return
    with get_connection() as conn:
        conn.execute(sql)


def insert_raw_articles(source, items, conn=None):
    """Enregistre les éléments bruts d'une source dans raw_articles.

    Chaque élément est un dict qui doit contenir `external_id` (l'identifiant de l'article
    chez la source, ex. l'id arXiv) ; tout le dict est stocké dans `payload`.
    Les éléments déjà présents (même source + external_id) sont ignorés.
    Renvoie le nombre d'éléments réellement ajoutés."""
    if conn is None:
        with get_connection() as conn:
            return insert_raw_articles(source, items, conn)

    valid = [it for it in items if it.get("external_id")]
    inserted = 0
    with conn.cursor() as cur:
        for it in valid:
            cur.execute(
                """INSERT INTO raw_articles (source, external_id, payload)
                   VALUES (%s, %s, %s)
                   ON CONFLICT (source, external_id) DO NOTHING""",
                (source, str(it["external_id"]), json.dumps(it, default=str)),
            )
            inserted += cur.rowcount
    log_run(conn, source, fetched=len(items), inserted=inserted,
            duplicates=len(valid) - inserted, rejected=len(items) - len(valid))
    return inserted


def log_run(conn, source, **counts):
    """Note une collecte dans ingestion_runs, si cette table existe.
    (Elle n'est pas encore dans db/schema.sql : à ajouter si l'équipe la garde.)"""
    if conn.execute("SELECT to_regclass('ingestion_runs') AS t").fetchone()["t"] is None:
        return
    conn.execute(
        """INSERT INTO ingestion_runs (source, fetched, inserted, duplicates, rejected)
           VALUES (%(source)s, %(fetched)s, %(inserted)s, %(duplicates)s, %(rejected)s)""",
        {"source": source, **counts},
    )


if __name__ == "__main__":
    with get_connection() as conn:
        version = conn.execute("SELECT version() AS v").fetchone()["v"]
        tables = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY 1"
        ).fetchall()
    print("Connexion OK :", version.split(",")[0])
    print("Tables :", [t["tablename"] for t in tables])
