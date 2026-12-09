import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from datasets import Dataset
from pydantic_evals import Case

from evaluations.capability_runner import CapabilityRunResult
from evaluations.evaluators import NumberMatchEvaluator
from evaluations.qa import run_qa_benchmark
from evaluations.results import resume_rows, run_metadata_path
from haiku.rag.config.models import AppConfig
from tests.specs import stub_spec

RUN = {
    "dataset": "test",
    "document_filter": None,
    "pair_key": "question_id",
    "config_hash": "h",
    "git_sha": "s",
    "git_dirty": False,
    "db_path": "/db",
    "db_documents": 2,
    "db_chunks": 3,
    "db_embedder_provider": "ollama",
    "db_embedder_model": "e",
    "db_embedder_dim": 4,
    "db_version": "0.116.0",
    "db_written_at": "2026-12-08T00:00:00",
}


def _row(case: str, passed: bool | None, aborted: bool = False, run_id: str = "r1"):
    return {
        "case_name": case,
        "key": case,
        "passed": passed,
        "aborted": aborted,
        "run_id": run_id,
        "trace_id": f"trace-{run_id}",
    }


def _file(directory: Path, rows: list[dict], runs: dict[str, dict]) -> Path:
    path = directory / "run-x.t.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    for run_id, metadata in runs.items():
        run_metadata_path(directory, run_id).write_text(json.dumps(metadata))
    return path


class TestResumeRows:
    def test_keeps_verdicts_and_drops_aborts_and_unjudged(self, tmp_path: Path):
        rows = [_row("a", True), _row("b", False), _row("c", None, aborted=True)]
        rows.append(_row("d", None))
        path = _file(tmp_path, rows, {"r1": RUN})
        assert resume_rows(path, RUN) == rows[:2]

    def test_reads_the_rows_of_every_run_in_the_file(self, tmp_path: Path):
        rows = [_row("a", True), _row("b", False, run_id="r2")]
        path = _file(tmp_path, rows, {"r1": RUN, "r2": RUN})
        assert resume_rows(path, RUN) == rows

    @pytest.mark.parametrize(
        "key", ["config_hash", "git_sha", "db_chunks", "db_written_at", "dataset"]
    )
    def test_refuses_a_run_that_differs(self, tmp_path: Path, key: str):
        path = _file(tmp_path, [_row("a", True)], {"r1": RUN})
        with pytest.raises(ValueError, match=key):
            resume_rows(path, {**RUN, key: "other"})

    @pytest.mark.parametrize("recorded, current", [(True, False), (False, True)])
    def test_refuses_uncommitted_changes(
        self, tmp_path: Path, recorded: bool, current: bool
    ):
        path = _file(
            tmp_path, [_row("a", True)], {"r1": {**RUN, "git_dirty": recorded}}
        )
        with pytest.raises(ValueError, match="uncommitted"):
            resume_rows(path, {**RUN, "git_dirty": current})

    def test_refuses_to_resume_a_rejudged_file_with_a_plain_run(self, tmp_path: Path):
        path = _file(
            tmp_path, [_row("a", True)], {"r1": {**RUN, "rejudged_from": "/arm.jsonl"}}
        )
        with pytest.raises(ValueError, match="rejudged_from"):
            resume_rows(path, RUN)

    def test_refuses_a_changed_configured_database(self, tmp_path: Path):
        recorded = {**RUN, "db_fingerprints": {"papers": {"db_chunks": 3}}}
        path = _file(tmp_path, [_row("a", True)], {"r1": recorded})
        with pytest.raises(ValueError, match="db_fingerprints"):
            resume_rows(path, {**RUN, "db_fingerprints": {"papers": {"db_chunks": 4}}})

    def test_refuses_rows_that_name_no_run(self, tmp_path: Path):
        row = _row("a", True)
        del row["run_id"]
        path = _file(tmp_path, [row], {})
        with pytest.raises(ValueError, match="run id"):
            resume_rows(path, RUN)

    def test_refuses_a_run_without_its_metadata(self, tmp_path: Path):
        path = _file(tmp_path, [_row("a", True)], {})
        with pytest.raises(ValueError, match="r1"):
            resume_rows(path, RUN)


def _spec():
    return stub_spec(
        qa_loader=lambda: Dataset.from_list([{"q": "q1"}, {"q": "q2"}, {"q": "q3"}]),
        qa_case_builder=lambda idx, doc: Case(
            name=f"case-{idx}",
            inputs=doc["q"],
            expected_output="42",
            metadata={"question_id": str(idx)},
        ),
        qa_evaluator=NumberMatchEvaluator(),
    )


async def _answer(*, question: str, **_) -> CapabilityRunResult:
    if question == "q2":
        raise RuntimeError("connection dropped")
    return CapabilityRunResult(answer="ANSWER: 42")


def _rows(path: Path) -> dict[str, dict]:
    rows = (json.loads(line) for line in path.read_text().splitlines())
    return {row["case_name"]: row for row in rows}


class TestResumedRun:
    @pytest.fixture(autouse=True)
    def committed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "evaluations.experiment.code_revision",
            lambda: {"git_sha": "s", "git_dirty": False},
        )

    async def _first(self, tmp_path: Path) -> Path:
        with patch("evaluations.qa.run_capability_question", side_effect=_answer):
            await run_qa_benchmark(
                _spec(),
                AppConfig(),
                db_path=tmp_path / "test.lancedb",
                results_dir=tmp_path,
            )
        (path,) = tmp_path.glob("test_qa_evaluation.*.jsonl")
        return path

    async def test_a_run_records_its_metadata_and_every_row_its_run(
        self, tmp_path: Path
    ):
        rows = _rows(await self._first(tmp_path))
        run_ids = {row["run_id"] for row in rows.values()}
        assert len(run_ids) == 1
        recorded = json.loads(run_metadata_path(tmp_path, run_ids.pop()).read_text())
        assert recorded["dataset"] == "test"
        assert recorded["config_hash"]

    async def test_reruns_only_the_aborted_case(self, tmp_path: Path):
        first = await self._first(tmp_path)
        kept = _rows(first)
        assert kept["case-2"]["aborted"] is True

        answer = AsyncMock(return_value=CapabilityRunResult(answer="ANSWER: 42"))
        with patch("evaluations.qa.run_capability_question", answer):
            await run_qa_benchmark(
                _spec(),
                AppConfig(),
                db_path=tmp_path / "test.lancedb",
                results_dir=tmp_path,
                resume=first,
            )

        assert [call.kwargs["question"] for call in answer.await_args_list] == ["q2"]
        (resumed,) = set(tmp_path.glob("test_qa_evaluation.*.jsonl")) - {first}
        rows = _rows(resumed)
        assert list(rows) == ["case-1", "case-2", "case-3"]
        assert rows["case-1"] == kept["case-1"]
        assert rows["case-3"] == kept["case-3"]
        assert rows["case-2"]["passed"] is True
        assert rows["case-2"]["run_id"] != kept["case-2"]["run_id"]

    async def test_a_resumed_run_starts_its_partial_file_with_the_kept_rows(
        self, tmp_path: Path
    ):
        first = await self._first(tmp_path)
        seen: list[set[str]] = []

        async def answer(**_) -> CapabilityRunResult:
            (partial,) = tmp_path.glob("*.partial.jsonl")
            seen.append(set(_rows(partial)))
            return CapabilityRunResult(answer="ANSWER: 42")

        with patch("evaluations.qa.run_capability_question", side_effect=answer):
            await run_qa_benchmark(
                _spec(),
                AppConfig(),
                db_path=tmp_path / "test.lancedb",
                results_dir=tmp_path,
                resume=first,
            )
        assert seen == [{"case-1", "case-3"}]

    async def test_resuming_into_another_directory_brings_the_kept_runs_metadata(
        self, tmp_path: Path
    ):
        first = await self._first(tmp_path)
        kept_run = _rows(first)["case-1"]["run_id"]
        elsewhere = tmp_path / "elsewhere"
        answer = AsyncMock(return_value=CapabilityRunResult(answer="ANSWER: 42"))
        with patch("evaluations.qa.run_capability_question", answer):
            await run_qa_benchmark(
                _spec(),
                AppConfig(),
                db_path=tmp_path / "test.lancedb",
                results_dir=elsewhere,
                resume=first,
            )
        assert run_metadata_path(elsewhere, kept_run).read_text() == (
            run_metadata_path(tmp_path, kept_run).read_text()
        )

    async def test_a_resumed_run_reports_the_whole_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        first = await self._first(tmp_path)
        answer = AsyncMock(return_value=CapabilityRunResult(answer="ANSWER: 7"))
        with patch("evaluations.qa.run_capability_question", answer):
            await run_qa_benchmark(
                _spec(),
                AppConfig(),
                db_path=tmp_path / "test.lancedb",
                results_dir=tmp_path,
                resume=first,
            )
        out = capsys.readouterr().out
        assert "Resumed file: 2 of 3 cases passed" in out
        assert "QA Benchmark Results (rerun cases only)" in out

    async def test_refuses_kept_cases_outside_the_selection(self, tmp_path: Path):
        first = await self._first(tmp_path)
        with pytest.raises(ValueError, match="3"):
            await run_qa_benchmark(
                _spec(),
                AppConfig(),
                limit=2,
                db_path=tmp_path / "test.lancedb",
                results_dir=tmp_path,
                resume=first,
            )

    async def test_refuses_a_file_with_nothing_to_rerun(self, tmp_path: Path):
        first = await self._first(tmp_path)
        answer = AsyncMock(return_value=CapabilityRunResult(answer="ANSWER: 42"))
        with patch("evaluations.qa.run_capability_question", answer):
            await run_qa_benchmark(
                _spec(),
                AppConfig(),
                db_path=tmp_path / "test.lancedb",
                results_dir=tmp_path,
                resume=first,
            )
        (resumed,) = set(tmp_path.glob("test_qa_evaluation.*.jsonl")) - {first}
        with pytest.raises(ValueError, match="nothing to rerun"):
            await run_qa_benchmark(
                _spec(),
                AppConfig(),
                db_path=tmp_path / "test.lancedb",
                results_dir=tmp_path,
                resume=resumed,
            )
