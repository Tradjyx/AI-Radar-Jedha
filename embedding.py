"""Calcule les embeddings des articles et les enregistre dans Neon.

Pour lancer : python embedding.py
Ne calcule que les articles qui n'ont pas encore d'embedding, donc on peut le relancer sans risque.
"""
import os

import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine, text

# --- Connexion à Neon (l'URL est dans le fichier .env) ---
load_dotenv()
engine = create_engine(os.getenv("DATABASE_URL"))

# --- Modèle d'embedding (multilingue, vecteurs de 384 nombres) ---
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


def compute_embeddings():
    """Encode les articles sans embedding et enregistre les vecteurs dans Neon."""
    # On crée la colonne si elle n'existe pas encore
    with engine.connect() as conn:
        conn.execute(text("ALTER TABLE articles ADD COLUMN IF NOT EXISTS embedding vector(384);"))
        conn.commit()

    # Articles qui n'ont pas encore d'embedding
    todo = pd.read_sql("SELECT id, abstract FROM articles WHERE embedding IS NULL", engine)
    print(len(todo), "articles à encoder")
    if len(todo) == 0:
        return

    # Texte -> vecteurs
    embeddings = model.encode(todo["abstract"].tolist(), show_progress_bar=False)

    # Enregistrement dans la base (pgvector veut le vecteur sous forme de texte "[0.1, 0.2, ...]")
    params = [
        {"id": int(i), "emb": str(vec.tolist())}
        for i, vec in zip(todo["id"], embeddings)
    ]
    with engine.connect() as conn:
        conn.execute(
            text("UPDATE articles SET embedding = CAST(:emb AS vector) WHERE id = :id"),
            params,
        )
        conn.commit()
    print(len(params), "embeddings enregistrés")


def search(question, k=5):
    """Retourne les k articles les plus proches de la question."""
    q_vec = str(model.encode(question).tolist())
    query = text("""
        SELECT title, abstract, url, 1 - (embedding <=> CAST(:q AS vector)) AS score
        FROM articles
        ORDER BY embedding <=> CAST(:q AS vector)
        LIMIT :k
    """)
    return pd.read_sql(query, engine, params={"q": q_vec, "k": k})


if __name__ == "__main__":
    compute_embeddings()
