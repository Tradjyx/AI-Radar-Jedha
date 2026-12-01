"""Comptes utilisateurs : inscription et connexion par pseudo + mot de passe.

Sécurité :
- le mot de passe n'est jamais stocké ni affiché : on garde seulement son empreinte scrypt,
  calculée avec un sel aléatoire propre à chaque compte (deux mots de passe identiques
  donnent deux empreintes différentes) ;
- la vérification compare les empreintes en temps constant (hmac.compare_digest) ;
- les messages d'erreur ne disent pas si c'est le pseudo ou le mot de passe qui est faux.
Tout est dans la bibliothèque standard Python : aucune dépendance en plus.

« Se souvenir de moi » : à la connexion, on crée un jeton aléatoire que le navigateur garde
dans un cookie ; la base ne stocke que son empreinte SHA-256. Au rafraîchissement de la page,
le cookie est relu et redonne l'utilisateur, tant que le jeton n'a pas expiré (SESSION_DAYS).

Tables utilisées : users et user_sessions (voir db/schema.sql).
"""
import base64
import hashlib
import hmac
import os
import re
import secrets

from core.db import get_connection
from core.profile import refresh_profile

USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,30}$")
MIN_PASSWORD = 8
SESSION_DAYS = 30  # durée de « Se souvenir de moi »

# Paramètres scrypt (coût ~16 Mo de mémoire par calcul) : lent pour un attaquant, rapide pour nous
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2 ** 14, 8, 1


class AuthError(ValueError):
    """Erreur à afficher telle quelle à l'utilisateur."""


# --- Empreintes de mot de passe ------------------------------------------------------------

def hash_password(password):
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P)
    b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${b64(salt)}${b64(digest)}"


def verify_password(password, stored):
    try:
        algo, n, r, p, salt, digest = stored.split("$")
        if algo != "scrypt":
            return False
        expected = base64.b64decode(digest)
        actual = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt),
                                n=int(n), r=int(r), p=int(p), dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


# --- Règles -------------------------------------------------------------------------------

def normalize_username(username):
    return (username or "").strip().lower()


def check_new_account(username, password, confirm):
    if not USERNAME_RE.match(username):
        raise AuthError("Le pseudo doit faire 3 à 30 caractères : lettres, chiffres, « _ », « . » ou « - ».")
    if len(password) < MIN_PASSWORD:
        raise AuthError(f"Le mot de passe doit faire au moins {MIN_PASSWORD} caractères.")
    if password != confirm:
        raise AuthError("Les deux mots de passe ne sont pas identiques.")


# --- Base ---------------------------------------------------------------------------------

USER_COLUMNS = "id, username, interests, created_at"


def create_user(username, password, confirm, conn=None):
    """Crée un compte et renvoie l'utilisateur (dict). Lève AuthError si c'est refusé."""
    username = normalize_username(username)
    check_new_account(username, password, confirm)
    if conn is None:
        with get_connection() as conn:
            return _insert_user(conn, username, password)
    return _insert_user(conn, username, password)


def _insert_user(conn, username, password):
    row = conn.execute(
        f"""INSERT INTO users (username, password_hash, last_login_at)
            VALUES (%s, %s, now())
            ON CONFLICT (username) DO NOTHING
            RETURNING {USER_COLUMNS}""",
        (username, hash_password(password)),
    ).fetchone()
    if row is None:
        raise AuthError("Ce pseudo est déjà pris.")
    return row


def authenticate(username, password, conn=None):
    """Renvoie l'utilisateur si pseudo et mot de passe sont bons, sinon lève AuthError."""
    username = normalize_username(username)
    if conn is None:
        with get_connection() as conn:
            return _authenticate(conn, username, password)
    return _authenticate(conn, username, password)


def _authenticate(conn, username, password):
    row = conn.execute("SELECT id, password_hash FROM users WHERE username = %s",
                       (username,)).fetchone()
    # on calcule une empreinte même si le pseudo n'existe pas : même durée de réponse
    stored = row["password_hash"] if row else hash_password("pseudo-inconnu")
    if not row or not verify_password(password, stored):
        raise AuthError("Pseudo ou mot de passe incorrect.")
    return conn.execute(
        f"UPDATE users SET last_login_at = now() WHERE id = %s RETURNING {USER_COLUMNS}",
        (row["id"],),
    ).fetchone()


# --- Centres d'intérêt -----------------------------------------------------------------------

def save_interests(user_id, interests, valid_themes, conn=None):
    """Enregistre les thèmes choisis (au moins un, uniquement des thèmes connus).
    Renvoie l'utilisateur mis à jour."""
    chosen = [t for t in valid_themes if t in set(interests)]  # garde l'ordre de THEMES
    if not chosen:
        raise AuthError("Choisissez au moins un centre d'intérêt.")
    if conn is None:
        with get_connection() as conn:
            return _save_interests(conn, user_id, chosen)
    return _save_interests(conn, user_id, chosen)


def _save_interests(conn, user_id, chosen):
    user = conn.execute(
        f"UPDATE users SET interests = %s WHERE id = %s RETURNING {USER_COLUMNS}",
        (chosen, user_id),
    ).fetchone()
    refresh_profile(conn, user_id)  # les intérêts sont le point de départ du profil
    return user


# --- Se souvenir de moi : sessions gardées dans un cookie ------------------------------------

def _token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def _with_conn(conn, fn, *args):
    if conn is None:
        with get_connection() as conn:
            return fn(conn, *args)
    return fn(conn, *args)


def create_session(user_id, conn=None):
    """Crée une session et renvoie le jeton à mettre dans le cookie (jamais stocké en clair)."""
    token = secrets.token_urlsafe(32)
    _with_conn(conn, lambda c: c.execute(
        """INSERT INTO user_sessions (token_hash, user_id, expires_at)
           VALUES (%s, %s, now() + make_interval(days => %s))""",
        (_token_hash(token), user_id, SESSION_DAYS)))
    return token


def user_from_session(token, conn=None):
    """L'utilisateur du jeton, ou None si le jeton est absent, inconnu ou expiré."""
    if not token:
        return None
    return _with_conn(conn, lambda c: c.execute(
        f"""SELECT {", ".join("u." + col for col in USER_COLUMNS.split(", "))}
            FROM user_sessions s JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = %s AND s.expires_at > now()""",
        (_token_hash(token),)).fetchone())


def end_session(token, conn=None):
    """Déconnexion : le jeton ne marche plus, même si le cookie traîne encore quelque part.
    On en profite pour supprimer les sessions expirées."""
    if not token:
        return
    _with_conn(conn, lambda c: c.execute(
        "DELETE FROM user_sessions WHERE token_hash = %s OR expires_at <= now()",
        (_token_hash(token),)))
