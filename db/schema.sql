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
  processed_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);