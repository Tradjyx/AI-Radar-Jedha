"""Tests hors ligne de « Se souvenir de moi » (app/auth.py) : une fausse connexion remplace Neon.
Lancement : python -m pytest tests/test_sessions.py
"""
from app.auth import SESSION_DAYS, _token_hash, create_session, end_session, user_from_session


class FakeConn:
    """Note les requêtes et renvoie `row` à fetchone()."""
    def __init__(self, row=None):
        self.calls, self.row = [], row

    def execute(self, sql, params=()):
        self.calls.append((" ".join(sql.split()), params))
        return self

    def fetchone(self):
        return self.row


def test_token_is_random_and_only_its_hash_is_stored():
    conn = FakeConn()
    first, second = create_session(3, conn), create_session(3, conn)
    assert first != second and len(first) >= 40
    stored = [params for _, params in conn.calls]
    assert stored[0] == (_token_hash(first), 3, SESSION_DAYS)
    assert all(first not in map(str, p) and second not in map(str, p) for p in stored)


def test_lookup_uses_the_hash_and_ignores_expired_sessions():
    user = {"id": 3, "username": "elise", "interests": [], "created_at": None}
    conn = FakeConn(row=user)
    assert user_from_session("abc", conn) == user
    sql, params = conn.calls[0]
    assert params == (_token_hash("abc"),) and "expires_at > now()" in sql


def test_unknown_token_gives_no_user():
    assert user_from_session("inconnu", FakeConn(row=None)) is None


def test_missing_cookie_does_not_touch_the_database():
    conn = FakeConn()
    assert user_from_session(None, conn) is None and user_from_session("", conn) is None
    end_session(None, conn)
    assert conn.calls == []


def test_logout_deletes_the_session():
    conn = FakeConn()
    end_session("abc", conn)
    sql, params = conn.calls[0]
    assert sql.startswith("DELETE FROM user_sessions") and params == (_token_hash("abc"),)
