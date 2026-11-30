"""Profil utilisateur qui s'améliore à l'usage.

Le profil est un vecteur de la même « carte » que les articles (embeddings 384, colonne
users.profile_embedding). C'est une moyenne pondérée de vecteurs :

    profil = Σ poids × vecteur  /  Σ |poids|

avec :
- les centres d'intérêt choisis : le vecteur moyen des articles de ces thèmes (point de départ) ;
- chaque article ouvert (click)    : poids faible, positif ;
- chaque 👍 (like)                  : poids fort, positif  -> le profil se rapproche de l'article ;
- chaque 👎 (dislike)               : poids fort, négatif  -> le profil s'en éloigne ;
- chaque question posée au chat    : poids faible, positif (vecteur de la question).

Plus l'utilisateur interagit, plus ses signaux pèsent face au point de départ.
Le fil « Pour vous » trie ensuite les articles par proximité (cosinus) avec ce profil.

Tables : users.profile_embedding et user_signals (voir db/schema.sql).
"""
import json

import numpy as np

WEIGHTS = {
    "interests": 3.0,   # point de départ : les thèmes choisis à l'inscription
    "click": 1.0,       # a ouvert l'article (compté une fois par article)
    "like": 3.0,        # 👍
    "dislike": -3.0,    # 👎
    "chat": 1.0,        # question posée au chat
}
MAX_SIGNALS = 500       # on ne garde que les signaux les plus récents
VOTES = ("like", "dislike")


def to_array(value):
    """pgvector renvoie le vecteur en texte "[0.1,0.2,...]" : on le lit comme du JSON."""
    return np.asarray(json.loads(value) if isinstance(value, str) else value, dtype=float)


def unit(vector):
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


# --- Enregistrer les signaux ---------------------------------------------------------------

def record_click(conn, user_id, article_id):
    conn.execute("INSERT INTO user_signals (user_id, article_id, kind) VALUES (%s, %s, 'click')",
                 (user_id, article_id))


def record_vote(conn, user_id, article_id, vote):
    """👍 ou 👎. Remplace le vote précédent ; recliquer sur le même vote l'annule.
    Renvoie le vote en place après l'opération ('like', 'dislike' ou None)."""
    if vote not in VOTES:
        raise ValueError(f"vote inconnu : {vote}")
    previous = conn.execute(
        """DELETE FROM user_signals
           WHERE user_id = %s AND article_id = %s AND kind IN ('like', 'dislike')
           RETURNING kind""", (user_id, article_id)).fetchall()
    if any(row["kind"] == vote for row in previous):
        return None  # même vote recliqué : on l'annule
    conn.execute("INSERT INTO user_signals (user_id, article_id, kind) VALUES (%s, %s, %s)",
                 (user_id, article_id, vote))
    return vote


def record_chat(conn, user_id, question, embedding):
    """Question posée au chat. `embedding` : le vecteur de la question, déjà calculé par la
    recherche RAG (rag/retrieval.py) ; pas besoin de recharger le modèle ici."""
    conn.execute(
        """INSERT INTO user_signals (user_id, kind, question, embedding)
           VALUES (%s, 'chat', %s, CAST(%s AS vector))""",
        (user_id, question, str(list(map(float, embedding)))))


def get_votes(conn, user_id):
    """{article_id: 'like' | 'dislike'} pour afficher l'état des boutons."""
    rows = conn.execute(
        "SELECT article_id, kind FROM user_signals WHERE user_id = %s AND kind IN ('like', 'dislike')",
        (user_id,)).fetchall()
    return {row["article_id"]: row["kind"] for row in rows}


# --- Calculer le profil --------------------------------------------------------------------

def compute_profile(conn, user_id):
    """Moyenne pondérée des vecteurs (voir le haut du fichier). None si rien à moyenner."""
    terms = []  # (poids, vecteur)

    interests = conn.execute("SELECT interests FROM users WHERE id = %s",
                             (user_id,)).fetchone()["interests"]
    if interests:
        base = conn.execute(
            "SELECT avg(embedding)::text AS v FROM articles WHERE theme = ANY(%s) AND embedding IS NOT NULL",
            (list(interests),)).fetchone()["v"]
        if base:
            terms.append((WEIGHTS["interests"], unit(to_array(base))))

    rows = conn.execute(
        """SELECT s.article_id, s.kind, COALESCE(a.embedding, s.embedding)::text AS v
           FROM user_signals s LEFT JOIN articles a ON a.id = s.article_id
           WHERE s.user_id = %s AND COALESCE(a.embedding, s.embedding) IS NOT NULL
           ORDER BY s.created_at DESC LIMIT %s""",
        (user_id, MAX_SIGNALS)).fetchall()

    clicked = set()
    for row in rows:
        if row["kind"] == "click":  # un article ouvert 5 fois compte comme 1 clic
            if row["article_id"] in clicked:
                continue
            clicked.add(row["article_id"])
        terms.append((WEIGHTS[row["kind"]], unit(to_array(row["v"]))))

    return combine(terms)


def combine(terms):
    """Moyenne pondérée de [(poids, vecteur)], ramenée à une longueur 1. None si la liste est vide.
    Un poids négatif (👎) éloigne le résultat de son vecteur."""
    if not terms:
        return None
    total = sum(abs(w) for w, _ in terms)
    return unit(sum(w * v for w, v in terms) / total)


def refresh_profile(conn, user_id):
    """Recalcule le profil et l'enregistre dans users.profile_embedding. Renvoie le vecteur."""
    profile = compute_profile(conn, user_id)
    conn.execute("UPDATE users SET profile_embedding = CAST(%s AS vector) WHERE id = %s",
                 (None if profile is None else str(profile.tolist()), user_id))
    return profile
