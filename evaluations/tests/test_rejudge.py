import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from datasets import Dataset
from pydantic_ai import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_evals import Case

from evaluations.evaluators import NumberMatchEvaluator
from evaluations.qa import run_qa_benchmark
from evaluations.results import run_metadata_path
from haiku.rag.config.models import AppConfig
from tests.specs import stub_spec


def _spec(**overrides):
    fields = {
        "qa_loader": lambda: Dataset.from_list(
            [{"q": "q1"}, {"q": "q2"}, {"q": "q3"}, {"q": "q4"}]
        ),
        "qa_case_builder": lambda idx, doc: Case(
            name=f"case-{idx}",
            inputs=doc["q"],
            expected_output="42",
            metadata={"question_id": str(idx)},
        ),
        "qa_evaluator": NumberMatchEvaluator(),
    }
    return stub_spec(**{**fields, **overrides})


def _row(key: str, answer: str | None, aborted: bool = False) -> dict:
    return {
        "case_name": f"case-{key}",
        "key": key,
        "passed": None,
        "aborted": aborted,
        "answer": answer,
        "attributes": {"cited_uris": [f"u{key}"], "n_search_calls": int(key)},
        "run_id": "r1",
        "trace_id": "t1",
    }


def _stored(directory: Path) -> Path:
    path = directory / "arm.t1.jsonl"
    rows = [_row("1", "ANSWER: 42"), _row("2", "ANSWER: 7"), _row("3", None, True)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _rows(path: Path) -> dict[str, dict]:
    rows = (json.loads(line) for line in path.read_text().splitlines())
    return {row["case_name"]: row for row in rows}


def _never_answer(**_):
    raise AssertionError("the capability ran")


class TestRejudge:
    async def test_scores_the_stored_answers_without_running_the_capability(
        self, tmp_path: Path
    ):
        stored = _stored(tmp_path)
        with patch("evaluations.qa.run_capability_question", side_effect=_never_answer):
            await run_qa_benchmark(
                _spec(),
                AppConfig(),
                name="rejudged",
                db_path=tmp_path / "test.lancedb",
                results_dir=tmp_path,
                rejudge=stored,
            )

        (path,) = tmp_path.glob("rejudged.*.jsonl")
        rows = _rows(path)
        assert list(rows) == ["case-1", "case-2"]
        assert rows["case-1"]["passed"] is True
        assert rows["case-2"]["passed"] is False
        assert rows["case-2"]["answer"] == "ANSWER: 7"
        assert rows["case-2"]["attributes"] == _row("2", None)["attributes"]
        recorded = json.loads(
            run_metadata_path(tmp_path, rows["case-1"]["run_id"]).read_text()
        )
        assert recorded["rejudged_from"] == str(stored)

    async def test_refuses_a_file_without_answers(self, tmp_path: Path):
        path = tmp_path / "arm.t1.jsonl"
        path.write_text(json.dumps(_row("3", None, True)) + "\n")
        with pytest.raises(ValueError, match="no answer to judge"):
            await run_qa_benchmark(
                _spec(),
                AppConfig(),
                db_path=tmp_path / "test.lancedb",
                results_dir=tmp_path,
                rejudge=path,
            )

    async def test_refuses_cases_that_share_one_inputs_object(self, tmp_path: Path):
        question = "the same question"
        spec = _spec(
            qa_case_builder=lambda idx, doc: Case(
                name=f"case-{idx}",
                inputs=question,
                expected_output="42",
                metadata={"question_id": str(idx)},
            )
        )
        with pytest.raises(ValueError, match="share one inputs object"):
            await run_qa_benchmark(
                spec,
                AppConfig(),
                db_path=tmp_path / "test.lancedb",
                results_dir=tmp_path,
                rejudge=_stored(tmp_path),
            )

    async def test_refuses_to_resume_and_rejudge_at_once(self, tmp_path: Path):
        stored = _stored(tmp_path)
        with pytest.raises(ValueError, match="resume"):
            await run_qa_benchmark(
                _spec(),
                AppConfig(),
                db_path=tmp_path / "test.lancedb",
                results_dir=tmp_path,
                rejudge=stored,
                resume=stored,
            )

    @pytest.mark.parametrize("cap, peak", [(None, 1), (2, 2)])
    async def test_cases_run_side_by_side_up_to_the_judge_cap(
        self, tmp_path: Path, cap: int | None, peak: int
    ):
        running, seen, paired = 0, [], asyncio.Event()

        async def judge(messages, info) -> ModelResponse:
            nonlocal running
            running += 1
            seen.append(running)
            if running == 2:
                paired.set()
            # Held until two calls are in flight, or briefly when only one can be.
            try:
                await asyncio.wait_for(paired.wait(), 0.2)
            except TimeoutError:
                pass
            running -= 1
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name,
                        {"reason": "r", "pass": True, "score": 1.0},
                    )
                ]
            )

        config = AppConfig()
        config.evaluations.judge_max_concurrency = cap
        stored = tmp_path / "arm.t1.jsonl"
        stored.write_text(
            "".join(json.dumps(_row(k, "ANSWER: 42")) + "\n" for k in "1234")
        )
        with patch("evaluations.qa.get_model", return_value=FunctionModel(judge)):
            await run_qa_benchmark(
                _spec(qa_evaluator=None),
                config,
                db_path=tmp_path / "test.lancedb",
                results_dir=tmp_path,
                rejudge=stored,
            )
        assert max(seen) == peak


class TestCommand:
    async def test_a_rejudge_runs_only_the_qa_benchmark(self, tmp_path: Path):
        from unittest.mock import AsyncMock

        from evaluations.benchmark import evaluate_dataset

        with (
            patch("evaluations.benchmark.populate_db", new_callable=AsyncMock) as db,
            patch(
                "evaluations.benchmark.run_retrieval_benchmark", new_callable=AsyncMock
            ) as retrieval,
            patch(
                "evaluations.benchmark.run_qa_benchmark", new_callable=AsyncMock
            ) as qa,
        ):
            await evaluate_dataset(
                spec=_spec(),
                config=AppConfig(),
                skip_db=False,
                skip_retrieval=False,
                skip_qa=False,
                limit=None,
                name=None,
                db_path=tmp_path / "test.lancedb",
                rejudge=tmp_path / "arm.jsonl",
            )
        db.assert_not_awaited()
        retrieval.assert_not_awaited()
        assert qa.call_args[1]["rejudge"] == tmp_path / "arm.jsonl"

    async def test_a_live_run_cannot_rejudge(self, tmp_path: Path):
        from evaluations.benchmark import evaluate_dataset

        with pytest.raises(ValueError, match="live"):
            await evaluate_dataset(
                spec=_spec(live=True),
                config=AppConfig(),
                skip_db=True,
                skip_retrieval=True,
                skip_qa=False,
                limit=None,
                name=None,
                db_path=None,
                rejudge=tmp_path / "arm.jsonl",
            )

    def test_the_option_reaches_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        from typer.testing import CliRunner

        import evaluations.benchmark as benchmark

        seen = {}

        async def record(**kwargs) -> None:
            seen.update(kwargs)

        monkeypatch.setattr(benchmark, "evaluate_dataset", record)
        with patch("evaluations.benchmark.find_config_file", return_value=None):
            result = CliRunner().invoke(
                benchmark.app,
                [
                    "run",
                    "frames",
                    "--no-telemetry",
                    "--rejudge",
                    str(tmp_path / "a.jsonl"),
                ],
            )
        assert result.exit_code == 0, result.output
        assert seen["rejudge"] == tmp_path / "a.jsonl"
