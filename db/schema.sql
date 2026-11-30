CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS raw_articles (
  id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  source      TEXT NOT NULL,
  external_id TEXT NOT NULL,
  payload     JSONB NOT NULL,
  fetched_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (source, external_id)
);

CREATE TABLE IF NOT EXISTS articles (
  id               BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  raw_id           BIGINT NOT NULL UNIQUE REFERENCES raw_articles(id),
  title            TEXT NOT NULL,
  abstract         TEXT,
  authors          TEXT[],
  categories       TEXT[],
  primary_category TEXT,
  url              TEXT,
  pdf_url          TEXT,
  published_at     TIMESTAMPTZ,
  summary          TEXT,
  theme            TEXT,
  processed_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  -- vecteur du titre + résumé (processing/embed.py, modèle paraphrase-multilingual-MiniLM-L12-v2) :
  -- 384 = taille imposée par le modèle ; si on change de modèle, changer aussi cette taille
  embedding        vector(384)
);

-- Traçabilité des fiches en français (processing/summarize.py) : méthode « modèle · version de la
-- consigne » et date d'écriture. ALTER plutôt que dans le CREATE : CREATE TABLE IF NOT EXISTS
-- n'ajoute pas de colonne à une table qui existe déjà.
ALTER TABLE articles ADD COLUMN IF NOT EXISTS summary_method TEXT;
ALTER TABLE articles ADD COLUMN IF NOT EXISTS summarized_at  TIMESTAMPTZ;

-- Comptes utilisateurs de l'app (connexion par pseudo + mot de passe).
-- Le mot de passe n'est jamais stocké : seulement son empreinte (scrypt + sel), voir app/auth.py.
-- interests : thèmes choisis à l'inscription (noms de processing/themes.py).
-- profile_embedding : position de l'utilisateur sur la « carte » des embeddings (même modèle
-- que articles), calculée plus tard à partir de ses intérêts puis de ses lectures.
CREATE TABLE IF NOT EXISTS users (
  id                BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  username          TEXT NOT NULL UNIQUE,
  password_hash     TEXT NOT NULL,
  interests         TEXT[] NOT NULL DEFAULT '{}',
  profile_embedding vector(384),
  created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
  last_login_at     TIMESTAMPTZ
);

-- Sessions « Se souvenir de moi » : le navigateur garde un jeton dans un cookie, la base ne garde
-- que son empreinte SHA-256 (un vol de la base ne donne pas de jeton utilisable). Expire après
-- 30 jours ; « Se déconnecter » supprime la ligne (voir app/auth.py).
CREATE TABLE IF NOT EXISTS user_sessions (
  token_hash  TEXT PRIMARY KEY,
  user_id     BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  expires_at  TIMESTAMPTZ NOT NULL
);

-- Journal des collectes : une ligne par appel à insert_raw_articles (voir log_run dans core/db.py).
-- Dit quand et quoi (source, reçus, nouveaux, doublons, rejetés), pas qui ni comment.
CREATE TABLE IF NOT EXISTS ingestion_runs (
  id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  source      TEXT NOT NULL,
  fetched     INTEGER NOT NULL,
  inserted    INTEGER NOT NULL,
  duplicates  INTEGER NOT NULL,
  rejected    INTEGER NOT NULL,
  run_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Signaux d'usage qui font évoluer users.profile_embedding (voir core/profile.py) :
--   click   : l'utilisateur a ouvert l'article (signal positif faible) ;
--   like    : 👍 sur la carte (signal positif fort) ;
--   dislike : 👎 sur la carte (signal négatif fort, l'article sort du fil « Pour vous ») ;
--   chat    : question posée au chat ; pas d'article, on garde le vecteur de la question.
-- Un seul vote (like ou dislike) par utilisateur et par article : le dernier remplace l'ancien.
CREATE TABLE IF NOT EXISTS user_signals (
  id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  user_id     BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  article_id  BIGINT REFERENCES articles(id) ON DELETE CASCADE,
  kind        TEXT NOT NULL CHECK (kind IN ('click', 'like', 'dislike', 'chat')),
  question    TEXT,
  embedding   vector(384),
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  CHECK ((kind = 'chat') = (article_id IS NULL))
);
CREATE INDEX IF NOT EXISTS user_signals_user_idx ON user_signals (user_id, created_at DESC);
