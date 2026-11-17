import json
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic_evals.lifecycle import CaseLifecycle
from pydantic_evals.reporting import EvaluationReport, ReportCase, ReportCaseFailure

from haiku.rag.utils.paths import get_default_data_dir

RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass
class CaseOutcome:
    case_name: str
    key: str | None
    passed: bool | None
    cited: bool
    cited_map: float | None
    aborted: bool
    judge_decided_by: str | None = None
    system_one_model: str | None = None


def check_run_name(name: str) -> str:
    """The name, when it is one path component: letters, digits, dot, dash and
    underscore, opening with a letter or digit."""
    if not RUN_NAME.match(name):
        raise ValueError(f"not a run name: {name!r}")
    return name


def new_run_id() -> str:
    """Distinguishes concurrent runs that share a name."""
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"


def default_results_path() -> Path:
    return get_default_data_dir() / "evaluations" / "results"


def _key(metadata: Any, pair_key: str) -> str | None:
    value = metadata.get(pair_key) if isinstance(metadata, dict) else None
    return None if value is None else str(value)


def _trace(trace_id: str | None) -> str | None:
    """None for a missing trace and for the all-zero id a run without telemetry gets."""
    return None if trace_id is None or not trace_id.strip("0") else trace_id


def _passed(case: ReportCase) -> bool | None:
    verdict = case.assertions.get("answer_equivalent")
    if verdict is not None:
        return bool(verdict.value)
    for name in ("number_match", "letter_match"):
        score = case.scores.get(name)
        if score is not None:
            return float(score.value) >= 1.0
    return None


def _case_row(
    case: ReportCase, pair_key: str, trace_id: str | None, run_id: str
) -> dict[str, Any]:
    cited_map = case.scores.get("cited_map")
    verdict = case.assertions.get("answer_equivalent")
    decided_by = case.labels.get("answer_equivalent_decided_by")
    probability = case.scores.get("answer_equivalent_probability")
    served_model = case.labels.get("answer_equivalent_model")
    completeness = case.scores.get("answer_completeness")
    return {
        "case_name": case.name,
        "key": _key(case.metadata, pair_key),
        "passed": _passed(case),
        "cited": bool(case.attributes.get("cited_uris")),
        "cited_map": None if cited_map is None else float(cited_map.value),
        "answer_completeness": None
        if completeness is None
        else float(completeness.value),
        "aborted": False,
        "trace_id": _trace(case.trace_id) or _trace(trace_id),
        "answer": None if case.output is None else str(case.output),
        "reason": None if verdict is None else verdict.reason,
        "judge_decided_by": None if decided_by is None else decided_by.value,
        "judge_probability": None if probability is None else float(probability.value),
        "system_one_model": None if served_model is None else served_model.value,
        "attributes": dict(case.attributes),
        "task_duration": case.task_duration,
        "run_id": run_id,
    }


def _failure_row(
    failure: ReportCaseFailure, pair_key: str, trace_id: str | None, run_id: str
) -> dict[str, Any]:
    return {
        "case_name": failure.name,
        "key": _key(failure.metadata, pair_key),
        "passed": None,
        "cited": False,
        "cited_map": None,
        "aborted": True,
        "trace_id": _trace(failure.trace_id) or _trace(trace_id),
        "answer": None,
        "reason": failure.error_message,
        "judge_decided_by": None,
        "judge_probability": None,
        "system_one_model": None,
        "attributes": {},
        "task_duration": None,
        "run_id": run_id,
    }


def partial_path(directory: Path, name: str, run_id: str) -> Path:
    """Where a run appends its cases while it is still running."""
    return directory / f"{name}.{run_id}.partial.jsonl"


def case_writer(
    directory: Path,
    *,
    name: str,
    pair_key: str,
    run_id: str,
    kept: Sequence[dict[str, Any]] = (),
) -> type[CaseLifecycle]:
    """A pydantic-evals lifecycle appending one row per case as it finishes,
    after the `kept` rows of a resumed run."""
    check_run_name(name)
    path = partial_path(directory, name, run_id)
    directory.mkdir(parents=True, exist_ok=True)
    if kept:
        path.write_text("".join(json.dumps(row) + "\n" for row in kept))

    class Writer(CaseLifecycle):
        async def teardown(self, result: ReportCase | ReportCaseFailure | None) -> None:
            if result is None:
                return
            row = (
                _failure_row(result, pair_key, None, run_id)
                if isinstance(result, ReportCaseFailure)
                else _case_row(result, pair_key, None, run_id)
            )
            with path.open("a") as out:
                out.write(json.dumps(row) + "\n")

    return Writer


def write_results(
    report: EvaluationReport,
    *,
    name: str,
    pair_key: str,
    directory: Path,
    run_id: str,
    kept: Sequence[dict[str, Any]] = (),
) -> Path:
    """One JSON line per case, failures included as aborted, plus the `kept`
    rows of a resumed run, sorted by case name, to `<name>.<trace id>.jsonl`
    (`notrace-<run id>` without a trace). Raises rather than overwrite a file,
    and removes the run's partial file."""
    check_run_name(name)
    rows = [*kept]
    rows += [
        _case_row(case, pair_key, report.trace_id, run_id) for case in report.cases
    ]
    rows += [
        _failure_row(failure, pair_key, report.trace_id, run_id)
        for failure in report.failures
    ]
    rows.sort(key=lambda row: row["case_name"])
    tag = _trace(report.trace_id) or f"notrace-{run_id}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.{tag}.jsonl"
    with path.open("x") as out:
        out.write("".join(json.dumps(row) + "\n" for row in rows))
    partial_path(directory, name, run_id).unlink(missing_ok=True)
    return path


def run_metadata_path(directory: Path, run_id: str) -> Path:
    return directory / f"{run_id}.run.json"


def copy_run_metadata(source: Path, directory: Path, run_ids: set[str]) -> None:
    """Copies each run's metadata file beside the rows it keeps."""
    directory.mkdir(parents=True, exist_ok=True)
    for run_id in run_ids:
        target = run_metadata_path(directory, run_id)
        if not target.exists():
            shutil.copyfile(run_metadata_path(source, run_id), target)


def write_run_metadata(directory: Path, run_id: str, metadata: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with run_metadata_path(directory, run_id).open("x") as out:
        json.dump(metadata, out, default=str)


# What a resumed run must share with every run whose rows it keeps.
RUN_IDENTITY = (
    "dataset",
    "document_filter",
    "pair_key",
    "config_hash",
    "git_sha",
    "db_path",
    "db_documents",
    "db_chunks",
    "db_embedder_provider",
    "db_embedder_model",
    "db_embedder_dim",
    "db_version",
    "db_written_at",
    "db_fingerprints",
    "rejudged_from",
)


def resume_rows(path: Path, metadata: dict[str, Any]) -> list[dict[str, Any]]:
    """The rows of `path` that carry a verdict, after checking that every run
    they came from matches `metadata`. Aborted and unjudged rows are left out,
    to run again."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    current = json.loads(json.dumps(metadata, default=str))
    if current.get("git_dirty"):
        raise ValueError("cannot resume from a checkout with uncommitted changes")
    for run_id in sorted({row.get("run_id") for row in rows}, key=str):
        if run_id is None:
            raise ValueError(f"{path} has rows without a run id: it cannot be resumed")
        recorded_path = run_metadata_path(path.parent, run_id)
        if not recorded_path.exists():
            raise ValueError(
                f"no metadata for run {run_id}: {recorded_path} is missing"
            )
        recorded = json.loads(recorded_path.read_text())
        if recorded.get("git_dirty"):
            raise ValueError(f"run {run_id} ran with uncommitted changes")
        for key in RUN_IDENTITY:
            if recorded.get(key) != current.get(key):
                raise ValueError(
                    f"run {run_id} has {key}={recorded.get(key)!r}, "
                    f"this run has {current.get(key)!r}"
                )
    return [row for row in rows if row["passed"] is not None and not row["aborted"]]


def read_results(path: Path) -> list[CaseOutcome]:
    return [
        CaseOutcome(
            case_name=row["case_name"],
            key=row["key"],
            passed=row["passed"],
            cited=bool(row["cited"]),
            cited_map=row["cited_map"],
            aborted=bool(row["aborted"]),
            judge_decided_by=row.get("judge_decided_by"),
            system_one_model=row.get("system_one_model"),
        )
        for row in (
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        )
    ]
