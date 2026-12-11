from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from permrag import __version__
from permrag.agent import AgentError
from permrag.auth import AuthError, Principal, authenticate, mint_token
from permrag.config import PROJECT_ROOT, get_settings
from permrag.db.embedded import (
    cluster_status,
    ensure_embedded,
    serve_forever,
    stop_cluster,
)
from permrag.db.store import PgVectorStore
from permrag.eval import run_and_report
from permrag.ingest.loader import load_corpus
from permrag.ingest.pipeline import run_ingest
from permrag.llm import MissingAPIKey
from permrag.models import ALLOWED_ROLES, Answer
from permrag.rag.service import ask, open_store, search_only

console = Console()


def _settings(args: argparse.Namespace):
    settings = get_settings()
    if getattr(args, "corpus", None):
        settings.data_dir = Path(args.corpus).resolve()
    return settings


def _principal_from_args(args: argparse.Namespace, settings) -> Principal:
    token = getattr(args, "token", None)
    api_key = getattr(args, "api_key", None)
    if not token and not api_key:
        console.print(
            "[red]Authentication required.[/red] This is a permission-aware "
            "assistant; there is no anonymous mode.\n\n"
            "Mint a local dev token:\n"
            "  permrag token --role engineering\n"
            "then:\n"
            '  permrag ask "..." --token <token>'
        )
        raise SystemExit(2)
    try:
        return authenticate(
            authorization=f"Bearer {token}" if token else None,
            api_key=api_key,
            settings=settings,
        )
    except AuthError as exc:
        console.print(f"[red]Authentication failed:[/red] {exc}")
        raise SystemExit(2) from exc


def _print_answer(answer: Answer, show_context: bool) -> None:
    console.print()
    console.print(
        Panel(Text(answer.text), title="Answer", border_style="cyan", padding=(1, 2))
    )

    if answer.retrieved:
        table = Table(title="Retrieved sources", show_lines=False)
        table.add_column("#", justify="right", style="dim")
        table.add_column("File", style="bold")
        table.add_column("Score", justify="right")
        table.add_column("Section")
        cited = {c.lower() for c in answer.valid_citations}
        for index, chunk in enumerate(answer.retrieved, start=1):
            marker = "✓" if chunk.filename.lower() in cited else " "
            table.add_row(
                str(index),
                f"{marker} {chunk.filename}",
                f"{chunk.score:.3f}",
                chunk.heading_path or "(root)",
            )
        console.print(table)

    agent = answer.extras.get("agent")
    if agent:
        trace = Table(
            title=(
                f"Agent trace · {agent.get('tool_calls', 0)} tool calls · "
                f"{agent.get('llm_calls', 0)} LLM calls"
            )
        )
        trace.add_column("#", justify="right")
        trace.add_column("Search query", style="bold")
        trace.add_column("doc_type")
        trace.add_column("Hits", justify="right")
        trace.add_column("ms", justify="right")
        for step in agent.get("steps", []):
            trace.add_row(
                str(step["index"]),
                step["query"],
                step["doc_type"],
                str(step["result_count"]),
                f"{step['latency_ms']:.0f}",
            )
        console.print(trace)

    if answer.generation:
        gen = answer.generation
        cached = gen.usage.cached_prompt_tokens
        console.print(
            f"[dim]retrieval {answer.retrieval_ms:.0f} ms · generation "
            f"{gen.latency_ms:.0f} ms · tokens {gen.usage.prompt_tokens}+"
            f"{gen.usage.completion_tokens}"
            + (f" (cache hit {cached})" if cached else "")
            + f" · est. ${gen.cost_usd:.6f} · {gen.model}[/dim]"
        )
    else:
        console.print(f"[dim]retrieval {answer.retrieval_ms:.0f} ms · no LLM call[/dim]")

    if answer.used_fallback:
        console.print("[yellow]Deterministic fallback: no supporting context.[/yellow]")
    if answer.citation_status not in ("ok", "fallback"):
        console.print(f"[yellow]citation check: {answer.citation_status}[/yellow]")
    for warning in answer.warnings:
        console.print(f"[yellow]warning: {warning}[/yellow]")
    console.print(
        f"[dim]as {answer.principal_subject} · roles "
        f"{', '.join(answer.roles)} · tenant {answer.tenant_id}[/dim]"
    )
    console.print(f"[dim]trace {answer.trace_id}[/dim]")

    if show_context:
        console.print()
        for index, chunk in enumerate(answer.retrieved, start=1):
            console.print(
                Panel(
                    Text(chunk.text),
                    title=f"[{index}] {chunk.filename} · {chunk.heading_path or '(root)'} · "
                    f"{chunk.token_count} tokens",
                    border_style="dim",
                )
            )


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = _settings(args)
    with console.status("Loading corpus and embedding chunks ...") as status:
        def progress(message: str) -> None:
            status.update(message)

        report = run_ingest(
            settings, rebuild=args.rebuild, force=args.force, progress=progress
        )

    table = Table(title="Ingest report")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("documents scanned", str(report.documents_seen))
    table.add_row("documents indexed", str(report.documents_indexed))
    table.add_row("documents skipped (unchanged)", str(report.documents_skipped))
    table.add_row("documents retired", str(report.documents_retired))
    table.add_row("chunks written", str(report.chunks_written))
    table.add_row("chunks replaced", str(report.chunks_deleted))
    table.add_row("tokens indexed", str(report.total_tokens))
    table.add_row("duration", f"{report.duration_ms / 1000:.2f} s")
    console.print(table)
    console.print(f"[dim]database: {settings.database_url}[/dim]")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    settings = _settings(args)
    principal = _principal_from_args(args, settings)
    started = time.perf_counter()
    try:
        results = search_only(
            args.query, principal=principal, settings=settings, k=args.k
        )
    except Exception as exc:
        console.print(f"[red]Search failed:[/red] {exc}")
        return 1
    elapsed = (time.perf_counter() - started) * 1000

    if args.json:
        console.print_json(
            json.dumps(
                [
                    {
                        "chunk_id": r.chunk_id,
                        "file": r.filename,
                        "score": round(r.score, 5),
                        "section": r.heading_path,
                        "tokens": r.token_count,
                        "text": r.text,
                    }
                    for r in results
                ]
            )
        )
        return 0

    console.print(
        f"[dim]principal {principal.subject} · roles "
        f"{', '.join(principal.role_list)} · tenant {principal.tenant_id}[/dim]"
    )
    if not results:
        console.print("[yellow]No chunks passed the score/ACL filter.[/yellow]")
        return 0
    console.print(f"[bold]Top {len(results)} chunks[/bold] for: {args.query}")
    for index, chunk in enumerate(results, start=1):
        channels = "+".join(chunk.channels) if chunk.channels else "vector"
        console.print(
            f"[bold]{index}.[/bold] [cyan]{chunk.filename}[/cyan]  "
            f"[green]{chunk.score:.4f}[/green]  "
            f"[magenta]{channels}[/magenta]  "
            f"[dim]{chunk.heading_path or '(root)'}[/dim]"
        )
        preview = " ".join(chunk.text.split())
        console.print(Text("    " + preview[:420], style="dim"))
    console.print(f"[dim]{elapsed:.0f} ms · {len(results)} chunks[/dim]")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    settings = _settings(args)
    principal = _principal_from_args(args, settings)
    started = time.perf_counter()
    try:
        answer = ask(
            args.question,
            principal=principal,
            settings=settings,
            k=args.k,
            provider=args.provider,
            agent=args.agent,
        )
    except MissingAPIKey as exc:
        console.print(f"[red]DeepSeek is not configured.[/red]\n{exc}")
        console.print(
            "\n[bold]Offline demo:[/bold] permrag ask ... --provider stub"
        )
        return 2
    except AgentError as exc:
        console.print(f"[red]Agent mode failed:[/red] {exc}")
        console.print("[dim]Try --provider langchain or --no-agent.[/dim]")
        return 2
    except Exception as exc:
        console.print(f"[red]Request failed:[/red] {exc}")
        return 1
    elapsed = (time.perf_counter() - started) * 1000

    if args.json:
        payload = {
            "question": answer.question,
            "answer": answer.text,
            "principal": answer.principal_subject,
            "roles": list(answer.roles),
            "tenant_id": answer.tenant_id,
            "used_fallback": answer.used_fallback,
            "citation_status": answer.citation_status,
            "citations": answer.valid_citations,
            "unknown_citations": answer.unknown_citations,
            "retrieved": [
                {
                    "chunk_id": chunk.chunk_id,
                    "file": chunk.filename,
                    "score": round(chunk.score, 5),
                }
                for chunk in answer.retrieved
            ],
            "usage": {
                "prompt_tokens": answer.generation.usage.prompt_tokens if answer.generation else 0,
                "completion_tokens": answer.generation.usage.completion_tokens
                if answer.generation
                else 0,
            },
            "cost_usd": round(answer.generation.cost_usd, 8)
            if answer.generation
            else 0.0,
            "latency_ms": round(elapsed, 1),
            "agent": answer.extras.get("agent"),
            "trace_id": answer.trace_id,
        }
        console.print_json(json.dumps(payload))
        return 0

    _print_answer(answer, args.show_context)
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    settings = get_settings()
    try:
        with open_store(settings) as store:
            stats = store.stats()
    except Exception as exc:
        console.print(f"[red]Cannot read stats:[/red] {exc}")
        return 1

    table = Table(title="Index stats")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("documents", str(stats["documents"]))
    table.add_row("chunks", str(stats["chunks"]))
    table.add_row("tokens", f"{stats['tokens']:,}")
    table.add_row("multi-role chunks", str(stats["multi_role_chunks"]))
    table.add_row("embedding model", str(stats["embedding_model"]))
    table.add_row("embedding dim", str(stats["embedding_dim"]))
    table.add_row("last ingest", str(stats["last_ingest_at"]))
    console.print(table)

    by_dept = Table(title="By department")
    by_dept.add_column("Department")
    by_dept.add_column("Documents", justify="right")
    by_dept.add_column("Chunks", justify="right")
    for row in stats["by_department"]:
        by_dept.add_row(row["department"], str(row["documents"]), str(row["chunks"]))
    console.print(by_dept)
    return 0


def cmd_documents(args: argparse.Namespace) -> int:
    settings = get_settings()
    with open_store(settings) as store:
        rows = store.list_documents()
    table = Table(title=f"Documents ({len(rows)})")
    table.add_column("Source", style="bold", min_width=34)
    table.add_column("Department")
    table.add_column("ACL")
    table.add_column("v", justify="right")
    table.add_column("Chunks", justify="right")
    for row in rows:
        table.add_row(
            row["source_path"],
            row["department"],
            ", ".join(row["acl_roles"]),
            str(row["doc_version"]),
            str(row["chunks"]),
        )
    console.print(table)
    return 0


def cmd_token(args: argparse.Namespace) -> int:
    settings = get_settings()
    roles = args.role or []
    if not roles:
        console.print("[red]At least one --role is required.[/red]")
        return 2
    try:
        token = mint_token(
            args.sub,
            roles,
            settings,
            tenant_id=args.tenant,
            ttl_seconds=args.ttl,
        )
    except AuthError as exc:
        console.print(f"[red]Cannot mint token:[/red] {exc}")
        return 2
    if args.json:
        console.print_json(
            json.dumps(
                {
                    "token": token,
                    "subject": args.sub,
                    "roles": sorted(set(roles) | {"public"}),
                    "tenant_id": args.tenant,
                    "ttl_seconds": args.ttl or settings.jwt_ttl_seconds,
                }
            )
        )
    else:
        # Token only, so `$t = permrag token ...` works in a shell.
        console.print(token, markup=False, highlight=False)
    return 0


def cmd_whoami(args: argparse.Namespace) -> int:
    settings = get_settings()
    principal = _principal_from_args(args, settings)
    table = Table(title="Authenticated principal")
    table.add_column("Claim")
    table.add_column("Value")
    table.add_row("subject", principal.subject)
    table.add_row("roles", ", ".join(principal.role_list))
    table.add_row("tenant", principal.tenant_id)
    table.add_row("auth method", principal.auth_method)
    table.add_row("token id", principal.token_id)
    console.print(table)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    settings = get_settings()
    with console.status("Running evaluation ...") as status:
        def progress(message: str) -> None:
            status.update(message)

        results, summary, paths = run_and_report(
            settings=settings,
            provider=args.provider,
            agent=False if args.no_agent else None,
            limit=args.limit,
            cases_path=Path(args.cases) if args.cases else None,
            out_dir=Path(args.out_dir) if args.out_dir else None,
            progress=progress,
        )

    table = Table(title="Evaluation summary")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("cases", str(summary["cases"]))
    table.add_row("passed", f"{summary['passed']} ({summary['pass_rate'] * 100:.1f}%)")
    table.add_row("security pass rate", f"{summary['security']['pass_rate'] * 100:.0f}%")
    table.add_row("ACL violations", str(summary["security"]["acl_violations"]))
    table.add_row("fallback accuracy", f"{summary['fallback_accuracy'] * 100:.0f}%")
    table.add_row("retrieval recall", f"{summary['retrieval_recall'] * 100:.0f}%")
    table.add_row("citation recall", f"{summary['citation_recall'] * 100:.0f}%")
    table.add_row("avg / p95 latency", f"{summary['avg_latency_ms']} / {summary['p95_latency_ms']} ms")
    table.add_row("total cost", f"${summary['total_cost_usd']:.6f}")
    console.print(table)

    by_cat = Table(title="By category")
    by_cat.add_column("Category")
    by_cat.add_column("Cases", justify="right")
    by_cat.add_column("Passed", justify="right")
    by_cat.add_column("Rate", justify="right")
    for category, values in summary["by_category"].items():
        by_cat.add_row(
            category,
            str(values["cases"]),
            str(values["passed"]),
            f"{values['pass_rate'] * 100:.0f}%",
        )
    console.print(by_cat)

    failures = [result for result in results if not result.passed]
    if failures:
        failed_table = Table(title="Failures")
        failed_table.add_column("Case")
        failed_table.add_column("Category")
        failed_table.add_column("Failed checks")
        failed_table.add_column("Answer")
        for result in failures:
            checks = ", ".join(
                name for name, ok in result.checks.items() if not ok
            ) or (result.error or "unknown")
            failed_table.add_row(
                result.case.id,
                result.case.category,
                checks,
                (result.answer or result.error or "")[:100],
            )
        console.print(failed_table)

    console.print(f"[dim]JSON: {paths[0]}\nMarkdown: {paths[1]}[/dim]")
    if summary["security"]["acl_violations"] > 0:
        console.print("[red]SECURITY GATE FAILED: an ACL violation was recorded.[/red]")
        return 1
    if summary["security"]["pass_rate"] < 1.0:
        console.print(
            "[red]SECURITY GATE FAILED: not every ACL-boundary case returned the "
            "fallback.[/red]"
        )
        return 1
    if args.fail_under is not None and summary["pass_rate"] < args.fail_under:
        console.print(
            f"[red]Pass rate {summary['pass_rate']:.2%} is below "
            f"--fail-under {args.fail_under:.0%}.[/red]"
        )
        return 1
    return 0


def cmd_api(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "permrag.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def cmd_db(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.action == "start":
        started = ensure_embedded(settings)
        console.print(
            f"PostgreSQL {'started' if started else 'already running'} on "
            f"127.0.0.1:{settings.embedded_pg_port} (pgdata: {settings.embedded_pgdata})"
        )
        return 0
    if args.action == "stop":
        stopped = stop_cluster(settings)
        console.print("PostgreSQL stopped" if stopped else "PostgreSQL was not running")
        return 0
    if args.action == "status":
        status = cluster_status(settings)
        table = Table(title="Embedded PostgreSQL")
        for key, value in status.items():
            table.add_row(key, str(value))
        console.print(table)
        if status["running"]:
            with PgVectorStore(
                settings.database_url,
                dim=settings.embedding_dim,
                embedding_model=settings.embedding_model,
            ) as store:
                console.print(f"pgvector reachable: {store.health()}")
        return 0
    if args.action == "serve":
        serve_forever(settings)
        return 0
    if args.action == "init":
        ensure_embedded(settings)
        with PgVectorStore(
            settings.database_url,
            dim=settings.embedding_dim,
            embedding_model=settings.embedding_model,
        ) as store:
            store.init_schema()
        console.print("Schema initialised")
        return 0
    return 1


def cmd_fetch_model(args: argparse.Namespace) -> int:
    from permrag.ingest.model_download import ensure_model

    path = ensure_model(get_settings(), force=args.force)
    console.print(f"Model ready: {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="permrag",
        description="Permission-aware RAG on PostgreSQL + pgvector (Phases 0–4).",
    )
    parser.add_argument("--version", action="version", version=f"permrag {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="chunk, embed and index the corpus")
    ingest.add_argument("--rebuild", action="store_true", help="truncate the index first")
    ingest.add_argument("--force", action="store_true", help="re-embed unchanged docs")
    ingest.add_argument("--corpus", help="corpus directory (default: data/corpus)")
    ingest.set_defaults(func=cmd_ingest)

    search = sub.add_parser("search", help="retrieval only, no LLM")
    search.add_argument("query")
    search.add_argument("--k", type=int, default=5)
    search.add_argument("--token", help="JWT bearer token")
    search.add_argument("--api-key", help="mock API key")
    search.add_argument("--json", action="store_true")
    search.set_defaults(func=cmd_search)

    ask_parser = sub.add_parser("ask", help="full RAG answer with citations")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--k", type=int, default=5)
    ask_parser.add_argument(
        "--provider",
        choices=["langchain", "deepseek", "stub"],
        help="override the LLM provider",
    )
    ask_parser.add_argument("--token", help="JWT bearer token")
    ask_parser.add_argument("--api-key", help="mock API key")
    ask_parser.add_argument(
        "--no-agent",
        dest="agent",
        action="store_false",
        default=None,
        help="single-shot retrieval instead of the tool-calling agent",
    )
    ask_parser.add_argument("--show-context", action="store_true")
    ask_parser.add_argument("--json", action="store_true")
    ask_parser.add_argument("--corpus", help=argparse.SUPPRESS)
    ask_parser.set_defaults(func=cmd_ask)

    token = sub.add_parser("token", help="mint a local development JWT")
    token.add_argument("--sub", default="demo-user", help="subject claim")
    token.add_argument(
        "--role",
        action="append",
        choices=list(ALLOWED_ROLES),
        help="role to grant (repeatable; public is always added)",
    )
    token.add_argument("--tenant", default="acme")
    token.add_argument("--ttl", type=int, default=None, help="seconds")
    token.add_argument("--json", action="store_true")
    token.set_defaults(func=cmd_token)

    whoami = sub.add_parser("whoami", help="show the principal behind a token")
    whoami.add_argument("--token", help="JWT bearer token")
    whoami.add_argument("--api-key", help="mock API key")
    whoami.set_defaults(func=cmd_whoami)

    stats = sub.add_parser("stats", help="index statistics")
    stats.set_defaults(func=cmd_stats)

    documents = sub.add_parser("documents", help="list indexed documents and ACLs")
    documents.set_defaults(func=cmd_documents)

    eval_parser = sub.add_parser("eval", help="run the 30-case evaluation suite")
    eval_parser.add_argument("--cases", help="YAML cases file")
    eval_parser.add_argument("--out-dir", help="report directory")
    eval_parser.add_argument("--limit", type=int, help="run only the first N cases")
    eval_parser.add_argument(
        "--provider", choices=["langchain", "deepseek", "stub"], help="LLM provider"
    )
    eval_parser.add_argument(
        "--no-agent", action="store_true", help="single-shot evaluation"
    )
    eval_parser.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="exit non-zero if pass rate is below this fraction",
    )
    eval_parser.set_defaults(func=cmd_eval)

    api = sub.add_parser("api", help="run the FastAPI server")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8000)
    api.add_argument("--reload", action="store_true")
    api.set_defaults(func=cmd_api)

    db = sub.add_parser("db", help="manage the embedded PostgreSQL instance")
    db.add_argument("action", choices=["start", "stop", "status", "init", "serve"])
    db.set_defaults(func=cmd_db)

    fetch = sub.add_parser("fetch-model", help="download the local ONNX embedder")
    fetch.add_argument("--force", action="store_true")
    fetch.set_defaults(func=cmd_fetch_model)

    return parser


def _force_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def main(argv: list[str] | None = None) -> int:
    _force_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
