"""LangSmith Judgment Evals adapter tests with a fully mocked JM client."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import UUID, uuid4

import pytest
from langsmith import EvaluationResult
from langsmith.schemas import Example, Run

from gae.integrations import JudgmentEvaluator


SPACE = UUID("11111111-1111-1111-1111-111111111111")


def make_run() -> Run:
    now = datetime.now(timezone.utc)
    return Run(id=uuid4(), name="target", run_type="chain", start_time=now,
               trace_id=uuid4(), inputs={"score": 0.8}, outputs={"score": 0.8})


def make_example() -> Example:
    return Example(id=uuid4(), inputs={"category": "quality"}, outputs={"expected_action": "pass"})


@pytest.fixture
def jm() -> Mock:
    client = Mock()
    client.score.return_value = SimpleNamespace(receipt_id=uuid4(), confidence=0.82,
                                                action="pass", tier="PROPOSE")
    client.jev.return_value = SimpleNamespace(delta=-0.04)
    return client


def evaluator(jm: Mock, **kwargs: object) -> JudgmentEvaluator:
    with patch("gae.integrations.langsmith_eval.JMClient", return_value=jm):
        options = {"factors_fn": lambda _run, _example: {"coherence": 0.7}}
        options.update(kwargs)
        return JudgmentEvaluator(api_key="jm_sk_test", space_id=SPACE,
                                 **options)


def test_initializes_with_space_id(jm: Mock) -> None:
    adapter = evaluator(jm)
    assert adapter.space_id == SPACE
    assert adapter.jm is jm


def test_call_returns_evaluation_result(jm: Mock) -> None:
    result = evaluator(jm)(make_run(), make_example())
    assert isinstance(result, EvaluationResult)
    assert result.key == "judgment_eval"
    assert isinstance(result.score, float)
    assert "JE action=pass" in (result.comment or "")


def test_extractors_receive_run_and_example(jm: Mock) -> None:
    category = Mock(return_value="quality")
    factors = Mock(return_value={"coherence": 0.7})
    adapter = evaluator(jm, category_fn=category, factors_fn=factors)
    run, example = make_run(), make_example()
    adapter(run, example)
    category.assert_called_once_with(run, example)
    factors.assert_called_once_with(run, example)
    assert jm.score.call_args.args[1] == "quality"


def test_factors_fn_is_required(jm: Mock) -> None:
    with patch("gae.integrations.langsmith_eval.JMClient", return_value=jm):
        with pytest.raises(ValueError, match="factors_fn is required"):
            JudgmentEvaluator(api_key="key", space_id=SPACE)


def test_ground_truth_auto_verifies(jm: Mock) -> None:
    adapter = evaluator(jm, ground_truth_fn=lambda _run, _example: "pass")
    adapter(make_run(), make_example())
    jm.verify.assert_called_once()
    assert jm.verify.call_args.args[4] == "pass"


def test_auto_verify_false_skips_verification(jm: Mock) -> None:
    adapter = evaluator(jm, ground_truth_fn=lambda _run, _example: "pass", auto_verify=False)
    adapter(make_run(), make_example())
    jm.verify.assert_not_called()


def test_none_ground_truth_skips_verification(jm: Mock) -> None:
    adapter = evaluator(jm, ground_truth_fn=lambda _run, _example: None)
    adapter(make_run(), make_example())
    jm.verify.assert_not_called()


def test_action_fn_is_used_in_comment(jm: Mock) -> None:
    adapter = evaluator(jm, action_fn=lambda _run, _example: "review")
    result = adapter(make_run(), make_example())
    assert "JE action=review" in (result.comment or "")


def test_jev_summary_calls_jev(jm: Mock) -> None:
    adapter = evaluator(jm)
    assert adapter.jev_summary() == -0.04
    jm.jev.assert_called_once_with(SPACE)


def test_space_name_resolves_from_paginated_listing(jm: Mock) -> None:
    jm.list_spaces.side_effect = [
        SimpleNamespace(items=[], next_cursor="next"),
        SimpleNamespace(items=[SimpleNamespace(id=SPACE, config=SimpleNamespace(name="quality"))], next_cursor=None),
    ]
    with patch("gae.integrations.langsmith_eval.JMClient", return_value=jm):
        adapter = JudgmentEvaluator(api_key="key", space_name="quality",
                                    factors_fn=lambda _run, _example: {"x": 0.5})
    assert adapter.space_id == SPACE
    assert jm.list_spaces.call_count == 2


def test_missing_langsmith_fails_at_call_time(jm: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = evaluator(jm)
    monkeypatch.setattr("gae.integrations.langsmith_eval._evaluation_result_type",
                        lambda: (_ for _ in ()).throw(ImportError("missing")))
    with pytest.raises(ImportError):
        adapter(make_run(), make_example())
