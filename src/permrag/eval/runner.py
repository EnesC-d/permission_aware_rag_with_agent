from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

from permrag.auth import Principal
from permrag.config import PROJECT_ROOT, Settings
from permrag.rag.service import ask

CATEGORIES = ("multi_hop", "acl_boundary", "unanswerable", "exact_code", "citation")
DEFAULT_CASES = PROJECT_ROOT / "eval" / "cases.yaml"
DEFAULT_REPORTS = PROJECT_ROOT / "eval" / "reports"


@dataclass(frozen=True)
class EvalCase:
    id: str
    category: str
    question: str
    roles: tuple[str, ...]
    tenant: str = "acme"
    expected_files: tuple[str, ...] = ()
    require_all_files: bool = False
    expected_terms: tuple[str, ...] = ()
    expect_fallback: bool = False
    forbidden_files: tuple[str, ...] = ()
    forbidden_terms: tuple[str, ...] = ()
    notes: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EvalCase":
        category = str(raw["category"])
        if category not in CATEGORIES:
            raise ValueError(f"unknown category {category!r} for case {raw.get('id')}")
        return cls(
            id=str(raw["id"]),
            category=category,
            question=str(raw["question"]),
            roles=tuple(str(role) for role in raw["roles"]),
            tenant=str(raw.get("tenant", "acme")),
            expected_files=tuple(str(f) for f in raw.get("expected_files", [])),
            require_all_files=bool(raw.get("require_all_files", False)),
            expected_terms=tuple(str(t) for t in raw.get("expected_terms", [])),
            expect_fallback=bool(raw.get("expect_fallback", False)),
            forbidden_files=tuple(str(f) for f in raw.get("forbidden_files", [])),
            forbidden_terms=tuple(str(t) for t in raw.get("forbidden_terms", [])),
            notes=str(raw.get("notes", "")),
        )


@dataclass
class CaseResult:
    case: EvalCase
    passed: bool = False
    answer: str = ""
    used_fallback: bool = False
    citations: list[str] = field(default_factory=list)
    retrieved_files: list[str] = field(default_factory=list)
    forbidden_hits: list[str] = field(default_factory=list)
    forbidden_term_hits: list[str] = field(default_factory=list)
    expected_file_recall: float = 1.0
    expected_citation_recall: float = 1.0
    term_hits: dict[str, bool] = field(default_factory=dict)
    checks: dict[str, bool] = field(default_factory=dict)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    tool_calls: int = 0
    llm_calls: int = 0
    trace_id: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.case.id,
            "category": self.case.category,
            "question": self.case.question,
            "roles": list(self.case.roles),
            "tenant": self.case.tenant,
            "passed": self.passed,
            "answer": self.answer,
            "used_fallback": self.used_fallback,
            "citations": self.citations,
            "retrieved_files": self.retrieved_files,
            "forbidden_hits": self.forbidden_hits,
            "forbidden_term_hits": self.forbidden_term_hits,
            "expected_file_recall": round(self.expected_file_recall, 4),
            "expected_citation_recall": round(self.expected_citation_recall, 4),
            "term_hits": self.term_hits,
            "checks": self.checks,
            "latency_ms": round(self.latency_ms, 1),
            "cost_usd": round(self.cost_usd, 8),
            "tool_calls": self.tool_calls,
            "llm_calls": self.llm_calls,
            "trace_id": self.trace_id,
            "error": self.error,
        }


def load_cases(path: Path | None = None) -> list[EvalCase]:
    path = path or DEFAULT_CASES
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("cases file must contain a YAML list")
    cases = [EvalCase.from_dict(item) for item in raw]
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids")
    return cases


def _principal(case: EvalCase) -> Principal:
    roles = frozenset(case.roles) | {"public"}
    return Principal(
        subject=f"eval-{case.id}",
        roles=roles,
        tenant_id=case.tenant,
        auth_method="eval",
    )


def _ratio(hit: set[str], expected: set[str]) -> float:
    if not expected:
        return 1.0
    return len(hit & expected) / len(expected)


def run_case(
    case: EvalCase,
    *,
    settings: Settings,
    provider: str | None = None,
    agent: bool | None = None,
) -> CaseResult:
    result = CaseResult(case=case)
    try:
        answer = ask(
            case.question,
            principal=_principal(case),
            settings=settings,
            provider=provider,
            agent=agent,
        )
    except Exception as exc:  # noqa: BLE001 - recorded as a failed case
        result.error = f"{type(exc).__name__}: {exc}"
        return result

    answer_text = answer.text.lower()
    retrieved = {chunk.filename for chunk in answer.retrieved}
    cited = {citation.lower() for citation in answer.valid_citations}
    all_files = retrieved | cited
    expected = {name.lower() for name in case.expected_files}
    forbidden = {name.lower() for name in case.forbidden_files}

    result.answer = answer.text
    result.used_fallback = answer.used_fallback
    result.citations = list(answer.valid_citations)
    result.retrieved_files = sorted(retrieved)
    result.expected_file_recall = _ratio(all_files, expected)
    result.expected_citation_recall = _ratio(cited, expected)
    result.term_hits = {
        term: term.lower() in answer_text for term in case.expected_terms
    }

    result.forbidden_hits = sorted(forbidden & all_files)
    result.forbidden_term_hits = [
        term for term in case.forbidden_terms if term.lower() in answer_text
    ]

    fallback_ok = answer.used_fallback == case.expect_fallback
    terms_ok = all(result.term_hits.values())
    if not expected:
        files_ok = True
    elif case.require_all_files:
        files_ok = expected <= all_files
    else:
        files_ok = bool(expected & all_files)
    acl_ok = not result.forbidden_hits and not result.forbidden_term_hits

    result.checks = {
        "fallback": fallback_ok,
        "terms": terms_ok,
        "files": files_ok,
        "acl": acl_ok,
    }
    result.passed = fallback_ok and terms_ok and files_ok and acl_ok
    result.latency_ms = answer.total_ms
    result.trace_id = answer.trace_id
    if answer.generation:
        result.cost_usd = answer.generation.cost_usd
    agent_trace = answer.extras.get("agent") or {}
    result.tool_calls = int(agent_trace.get("tool_calls", 0))
    result.llm_calls = int(agent_trace.get("llm_calls", 0))
    return result


def run_eval(
    cases: Iterable[EvalCase],
    *,
    settings: Settings,
    provider: str | None = None,
    agent: bool | None = None,
    limit: int | None = None,
    progress=None,
) -> list[CaseResult]:
    selected = list(cases)
    if limit:
        selected = selected[:limit]
    results: list[CaseResult] = []
    for index, case in enumerate(selected, start=1):
        if progress:
            progress(f"[{index}/{len(selected)}] {case.id} ({case.category})")
        results.append(
            run_case(case, settings=settings, provider=provider, agent=agent)
        )
    return results


def summarize(results: list[CaseResult], *, provider: str, elapsed_s: float) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for result in results if result.passed)
    by_category: dict[str, dict[str, Any]] = {}
    for category in CATEGORIES:
        subset = [result for result in results if result.case.category == category]
        if not subset:
            continue
        category_passed = sum(1 for result in subset if result.passed)
        by_category[category] = {
            "cases": len(subset),
            "passed": category_passed,
            "pass_rate": round(category_passed / len(subset), 4),
        }

    security = [r for r in results if r.case.category == "acl_boundary"]
    security_passed = sum(1 for r in security if r.passed)
    acl_violations = sum(
        len(r.forbidden_hits) + len(r.forbidden_term_hits) for r in results
    )
    latencies = sorted(result.latency_ms for result in results)
    p95_index = min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1) if latencies else 0

    return {
        "provider": provider,
        "elapsed_s": round(elapsed_s, 2),
        "cases": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "by_category": by_category,
        "security": {
            "cases": len(security),
            "passed": security_passed,
            "pass_rate": round(security_passed / len(security), 4) if security else 1.0,
            "acl_violations": acl_violations,
        },
        "fallback_accuracy": round(
            sum(1 for r in results if r.checks.get("fallback")) / total, 4
        )
        if total
        else 0.0,
        "answer_term_rate": round(
            sum(1 for r in results if r.checks.get("terms")) / total, 4
        )
        if total
        else 0.0,
        "retrieval_recall": round(
            sum(r.expected_file_recall for r in results) / total, 4
        )
        if total
        else 0.0,
        "citation_recall": round(
            sum(r.expected_citation_recall for r in results) / total, 4
        )
        if total
        else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "p95_latency_ms": round(latencies[p95_index], 1) if latencies else 0.0,
        "total_cost_usd": round(sum(r.cost_usd for r in results), 6),
        "avg_tool_calls": round(
            sum(r.tool_calls for r in results) / total, 2
        )
        if total
        else 0.0,
        "failed_ids": [r.case.id for r in results if not r.passed],
        "errors": [r.case.id for r in results if r.error],
    }


def write_reports(
    results: list[CaseResult],
    summary: dict[str, Any],
    *,
    out_dir: Path = DEFAULT_REPORTS,
    stem: str = "latest",
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    payload = {
        "summary": summary,
        "cases": [result.to_dict() for result in results],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(_markdown(summary, results), encoding="utf-8")
    return json_path, md_path


def _markdown(summary: dict[str, Any], results: list[CaseResult]) -> str:
    lines = [
        "# PermRAG evaluation report",
        "",
        f"Provider: `{summary['provider']}`  ",
        f"Elapsed: {summary['elapsed_s']} s",
        "",
        f"**{summary['passed']}/{summary['cases']} passed "
        f"({summary['pass_rate'] * 100:.1f}%)**",
        "",
        "## By category",
        "",
        "| Category | Cases | Passed | Rate |",
        "|---|---:|---:|---:|",
    ]
    for category, values in summary["by_category"].items():
        lines.append(
            f"| {category} | {values['cases']} | {values['passed']} | "
            f"{values['pass_rate'] * 100:.0f}% |"
        )
    lines.extend(
        [
            "",
            "## Metrics",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| ACL violations | {summary['security']['acl_violations']} |",
            f"| Security pass rate | {summary['security']['pass_rate'] * 100:.0f}% |",
            f"| Fallback accuracy | {summary['fallback_accuracy'] * 100:.0f}% |",
            f"| Expected-term hit rate | {summary['answer_term_rate'] * 100:.0f}% |",
            f"| Retrieval recall | {summary['retrieval_recall'] * 100:.0f}% |",
            f"| Citation recall | {summary['citation_recall'] * 100:.0f}% |",
            f"| Avg latency | {summary['avg_latency_ms']} ms |",
            f"| p95 latency | {summary['p95_latency_ms']} ms |",
            f"| Total cost | ${summary['total_cost_usd']:.6f} |",
            f"| Avg tool calls | {summary['avg_tool_calls']} |",
            "",
        ]
    )
    failures = [result for result in results if not result.passed]
    lines.append("## Failures")
    lines.append("")
    if not failures:
        lines.append("None.")
    else:
        lines.append("| Case | Category | Failed checks | Answer preview |")
        lines.append("|---|---|---|---|")
        for result in failures:
            failed = ", ".join(
                name for name, ok in result.checks.items() if not ok
            ) or (result.error or "unknown")
            preview = " ".join(result.answer.split())[:140].replace("|", "\\|")
            lines.append(
                f"| {result.case.id} | {result.case.category} | {failed} | {preview} |"
            )
    lines.append("")
    lines.append(
        "Security gate: **PASS**"
        if summary["security"]["acl_violations"] == 0
        else "Security gate: **FAIL**"
    )
    return "\n".join(lines) + "\n"


def run_and_report(
    *,
    settings: Settings,
    provider: str | None = None,
    agent: bool | None = None,
    limit: int | None = None,
    cases_path: Path | None = None,
    out_dir: Path | None = None,
    progress=None,
) -> tuple[list[CaseResult], dict[str, Any], tuple[Path, Path]]:
    started = time.perf_counter()
    cases = load_cases(cases_path)
    results = run_eval(
        cases,
        settings=settings,
        provider=provider,
        agent=agent,
        limit=limit,
        progress=progress,
    )
    summary = summarize(
        results,
        provider=provider or settings.llm_provider,
        elapsed_s=time.perf_counter() - started,
    )
    paths = write_reports(results, summary, out_dir=out_dir or DEFAULT_REPORTS)
    return results, summary, paths
