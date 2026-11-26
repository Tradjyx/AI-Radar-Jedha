"""Embeddings : articles (propres) -> colonne articles.embedding (pgvector).

Principe : le titre et l'abstract de chaque article sont assemblés puis transformés en
vecteur de 384 nombres par un modèle pré-entraîné (Hugging Face), puis stockés dans la
colonne articles.embedding. On ne calcule que les articles qui n'ont pas encore d'embedding
(embedding IS NULL) : on peut donc relancer le script tous les jours sans rien recalculer
pour rien.

Pré-requis : l'extension pgvector et la colonne
    ALTER TABLE articles ADD COLUMN IF NOT EXISTS embedding vector(384);
(la taille 384 est imposée par le modèle : si on change de modèle, il faut la changer
aussi, puis lancer --all).

Exemples :
    python -m processing.embed --dry-run   # compte les articles à encoder, n'écrit rien
    python -m processing.embed             # encode les articles qui n'ont pas d'embedding
    python -m processing.embed --all       # recalcule tout (après un changement de modèle,
                                           # de texte encodé, ou après processing.clean --all)
"""
import argparse

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"  # multilingue : question FR, articles EN
BATCH_SIZE = 64

# pgvector attend le vecteur sous forme de texte "[0.12, -0.03, ...]", d'où le CAST
UPDATE_SQL = "UPDATE articles SET embedding = CAST(%(emb)s AS vector) WHERE id = %(id)s"


def load_model():
    # import ici : le --dry-run n'a pas besoin de charger torch (long à démarrer)
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def build_text(title, abstract):
    """Texte envoyé au modèle : le titre d'abord (le modèle ne lit que le début du texte)."""
    parts = [(title or "").strip(), (abstract or "").strip()]
    return ". ".join(p for p in parts if p)


def process(conn, reprocess_all=False, dry_run=False, model=None):
    """Calcule et enregistre les embeddings manquants. Renvoie un petit bilan (dict)."""
    sql = ("SELECT id, title, abstract FROM articles "
           "WHERE ((abstract IS NOT NULL AND abstract <> '') OR (title IS NOT NULL AND title <> ''))")
    if not reprocess_all:
        sql += " AND embedding IS NULL"      # pas encore d'embedding
    sql += " ORDER BY id"
    rows = conn.execute(sql).fetchall()

    if dry_run or not rows:
        return {"examined": len(rows), "written": 0}

    model = model or load_model()
    written = 0
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        texts = [build_text(r["title"], r["abstract"]) for r in batch]
        vectors = model.encode(texts, show_progress_bar=False)
        params = [{"id": r["id"], "emb": str(v.tolist())} for r, v in zip(batch, vectors)]
        with conn.cursor() as cur:
            cur.executemany(UPDATE_SQL, params)
        written += len(params)
    return {"examined": len(rows), "written": written}


# --- Script ----------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Calcul des embeddings -> articles.embedding")
    parser.add_argument("--all", action="store_true", help="recalcule aussi les articles déjà encodés")
    parser.add_argument("--dry-run", action="store_true", help="compte sans écrire")
    args = parser.parse_args()

    from core.db import get_connection

    with get_connection() as conn:
        report = process(conn, args.all, args.dry_run)

    print(f"{report['examined']} articles à encoder, {report['written']} embeddings écrits")
    if args.dry_run:
        print("(dry-run : rien n'a été écrit)")


if __name__ == "__main__":
    main()