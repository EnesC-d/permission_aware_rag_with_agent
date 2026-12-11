from __future__ import annotations

import contextlib
import os
import socket
import subprocess
import time
from pathlib import Path

import psycopg
from psycopg import conninfo

from permrag.config import Settings


class EmbeddedPostgresError(RuntimeError):
    pass


def _pg_bin_dir() -> Path:
    try:
        import pgserver  # noqa: PLC0415 - optional dependency
    except ImportError as exc:  # pragma: no cover - depends on install extras
        raise EmbeddedPostgresError(
            "Embedded mode needs the 'pgserver' package. Install with "
            "`uv pip install pgserver`, or set PERMRAG_DB_MODE=external and "
            "point PERMRAG_DATABASE_URL at a pgvector instance."
        ) from exc
    return Path(pgserver.__file__).resolve().parent / "pginstall" / "bin"


def _exe(name: str) -> Path:
    path = _pg_bin_dir() / f"{name}.exe"
    if not path.exists():
        path = _pg_bin_dir() / name
    if not path.exists():
        raise EmbeddedPostgresError(f"PostgreSQL binary not found: {path}")
    return path


def is_initialized(pgdata: Path) -> bool:
    return (pgdata / "PG_VERSION").exists()


def port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def init_cluster(pgdata: Path) -> None:
    """Run initdb once, with trust auth on localhost only."""
    if is_initialized(pgdata):
        return
    pgdata.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(_exe("initdb")),
        "-D",
        str(pgdata),
        "-U",
        "postgres",
        "-A",
        "trust",
        "-E",
        "UTF8",
        "--locale=C",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise EmbeddedPostgresError(
            f"initdb failed ({result.returncode}): {result.stderr.strip()[-800:]}"
        )


def _postmaster_pid(pgdata: Path) -> int | None:
    pid_file = pgdata / "postmaster.pid"
    if not pid_file.exists():
        return None
    try:
        first = pid_file.read_text(encoding="utf-8").splitlines()[0].strip()
        return int(first)
    except (ValueError, IndexError, OSError):
        return None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def start_cluster(settings: Settings) -> None:
    pgdata = settings.embedded_pgdata
    host, port = "127.0.0.1", settings.embedded_pg_port

    init_cluster(pgdata)
    if port_open(host, port):
        return

    log_path = pgdata / "server.log"
    log_file = open(log_path, "ab")  # noqa: SIM115 - handed to the child process
    flags = 0
    if os.name == "nt":  # pragma: no cover - Windows only
        flags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS
    cmd = [
        str(_exe("postgres")),
        "-D",
        str(pgdata),
        "-p",
        str(port),
        "-h",
        host,
    ]
    try:
        subprocess.Popen(  # noqa: S603
            cmd,
            stdout=log_file,
            stderr=log_file,
            stdin=subprocess.DEVNULL,
            creationflags=flags,
            close_fds=True,
        )
    finally:
        log_file.close()

    deadline = time.monotonic() + settings.embedded_pg_start_timeout
    while time.monotonic() < deadline:
        if port_open(host, port):
            # The socket can accept before recovery finishes; a real query is
            # the only reliable readiness signal.
            try:
                with psycopg.connect(
                    f"host={host} port={port} dbname=postgres user=postgres",
                    connect_timeout=2,
                ):
                    return
            except psycopg.Error:
                pass
        time.sleep(0.25)
    raise EmbeddedPostgresError(
        f"PostgreSQL did not become ready on {host}:{port}. See {log_path}."
    )


def stop_cluster(settings: Settings) -> bool:
    pgdata = settings.embedded_pgdata
    if not is_initialized(pgdata):
        return False
    pid = _postmaster_pid(pgdata)
    if pid is None or not _pid_alive(pid):
        return False
    try:
        result = subprocess.run(
            [str(_exe("pg_ctl")), "stop", "-D", str(pgdata), "-m", "fast", "-w"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            return True
    except (subprocess.SubprocessError, OSError):
        pass
    # Fallback: terminate the postmaster; PostgreSQL handles a fast shutdown.
    with contextlib.suppress(OSError):
        os.kill(pid, 15)
    return True


def cluster_status(settings: Settings) -> dict[str, object]:
    pgdata = settings.embedded_pgdata
    pid = _postmaster_pid(pgdata) if is_initialized(pgdata) else None
    running = port_open("127.0.0.1", settings.embedded_pg_port)
    return {
        "initialized": is_initialized(pgdata),
        "running": running,
        "pid": pid if pid and _pid_alive(pid) else None,
        "pgdata": str(pgdata),
        "port": settings.embedded_pg_port,
    }


def _dsn_parts(dsn: str) -> dict[str, str]:
    return conninfo.conninfo_to_dict(dsn)


def ensure_database(settings: Settings) -> None:
    """Create the target database if it does not exist yet."""
    parts = _dsn_parts(settings.database_url)
    target = parts.get("dbname") or "permrag"
    if target == "postgres":
        return
    admin = dict(parts)
    admin["dbname"] = "postgres"
    admin_dsn = conninfo.make_conninfo(**admin)
    with psycopg.connect(admin_dsn, autocommit=True, connect_timeout=5) as conn:
        exists = conn.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (target,)
        ).fetchone()
        if not exists:
            # Identifier cannot be parameterised; validate conservatively.
            if not target.replace("_", "").isalnum():
                raise EmbeddedPostgresError(f"Unsafe database name: {target!r}")
            conn.execute(f'CREATE DATABASE "{target}"')


def serve_forever(settings: Settings) -> None:
    """Block while the embedded server runs (useful in containers/CI)."""
    start_cluster(settings)
    ensure_database(settings)
    print(
        f"PostgreSQL serving on 127.0.0.1:{settings.embedded_pg_port} "
        f"(pgdata: {settings.embedded_pgdata}). Ctrl+C to stop."
    )
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop_cluster(settings)


def ensure_embedded(settings: Settings) -> bool:
    """Start the embedded cluster and make sure the app database exists.

    Returns True if this call started the server.
    """
    already_running = port_open("127.0.0.1", settings.embedded_pg_port)
    start_cluster(settings)
    ensure_database(settings)
    return not already_running
