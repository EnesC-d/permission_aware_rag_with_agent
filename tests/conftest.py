from __future__ import annotations

import uuid

import psycopg
import pytest
from psycopg import conninfo

from permrag.config import Settings, get_settings
from permrag.db.embedded import ensure_embedded
from permrag.db.store import PgVectorStore


def _admin_dsn(dsn: str) -> str:
    parts = conninfo.conninfo_to_dict(dsn)
    parts["dbname"] = "postgres"
    return conninfo.make_conninfo(**parts)


@pytest.fixture(scope="session")
def pg_server():
    settings = get_settings()
    if settings.db_mode == "embedded":
        try:
            ensure_embedded(settings)
        except Exception as exc:  # pragma: no cover - environment dependent
            pytest.skip(f"embedded PostgreSQL unavailable: {exc}")
    try:
        with psycopg.connect(_admin_dsn(settings.database_url), connect_timeout=3):
            pass
    except psycopg.Error as exc:  # pragma: no cover
        pytest.skip(f"PostgreSQL unavailable: {exc}")
    return settings


@pytest.fixture()
def test_db(pg_server):
    # A schema (not a database) keeps setup cheap and lets tests run in
    # parallel later. search_path puts the schema first while keeping the
    # public pgvector type visible.
    schema = f"permrag_test_{uuid.uuid4().hex[:10]}"
    parts = conninfo.conninfo_to_dict(pg_server.database_url)
    parts.pop("options", None)
    admin = conninfo.make_conninfo(**parts)
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    scoped = dict(parts)
    scoped["options"] = f"-csearch_path={schema},public"
    dsn = conninfo.make_conninfo(**scoped)
    try:
        yield dsn
    finally:
        with psycopg.connect(admin, autocommit=True) as conn:
            conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


@pytest.fixture()
def store(test_db):
    with PgVectorStore(test_db, dim=384, embedding_model="test-hashing-384") as pg:
        pg.init_schema()
        pg.check_embedding_compat()
        yield pg


@pytest.fixture()
def test_settings(tmp_path, test_db):
    def _make(**overrides) -> Settings:
        corpus = overrides.pop("data_dir", tmp_path / "corpus")
        values = {
            "data_dir": corpus,
            "database_url": test_db,
            "db_mode": "external",
            "embedding_provider": "hashing",
            "embedding_dim": 384,
            "llm_provider": "stub",
            "top_k": 3,
            "min_score": 0.0,
            "trace_dir": tmp_path / "traces",
        }
        values.update(overrides)
        return Settings(**values)

    return _make
