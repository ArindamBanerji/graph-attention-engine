from uuid import uuid4
from unittest.mock import Mock

import pytest

from graph_attention_engine.integrations import base
from gae.integrations.base import JMAgentCallback


class Callback(JMAgentCallback):
    def extract_category(self, event):
        return event["category"]

    def extract_factors(self, event):
        return event["factors"]

    def extract_action(self, event):
        return event["action"]


@pytest.fixture
def client(monkeypatch):
    constructor = Mock()
    monkeypatch.setattr(base, "JMClient", constructor)
    client = constructor.return_value
    client.score.return_value.receipt_id = uuid4()
    client.create_task.return_value = uuid4()
    return client


@pytest.fixture
def event():
    return {"category": "claim", "factors": {"risk": 0.5}, "action": "pass"}


def test_score_and_review_stay_with_original_space(client, event):
    space = uuid4()
    client.resolve_agent_space.return_value = space
    cb = Callback("key", "url", agent_id=uuid4(), task_prefix="test")
    assert cb.score_event(event) == client.score.return_value
    args = client.score.call_args.args
    assert args[:3] == (space, "claim", {"risk": 0.5})
    assert args[3]["reference_id"].startswith("test-")
    client.resolve_agent_space.return_value = uuid4()
    cb.verify_event(event, "reject", "review-1")
    assert client.verify.call_args.args[:3] == (space, client.score.return_value.receipt_id, "review-1")
    assert client.verify.call_args.args[4] == "reject"
    assert client.score.call_args.kwargs["task_id"] == client.create_task.return_value
    assert client.verify.call_args.kwargs["task_id"] == client.create_task.return_value
    cb.verify_event(event, "reject", "review-1")
    assert client.verify.call_count == 1


def test_unreachable(client, event, caplog):
    client.score.side_effect = OSError()
    cb = Callback("key", "url", space_id=uuid4())
    assert cb.score_event(event) is None
    assert "OSError" in caplog.text


def test_rate_retry_preserves_request(client, event, monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(base.time, "sleep", sleep)
    client.score.side_effect = [base.JMRateLimitError(429, {}), client.score.return_value]
    with Callback("key", "url", space_id=uuid4()) as cb:
        assert cb.score_event(event)
    first, second = client.score.call_args_list
    assert first == second
    sleep.assert_called_once_with(2)
    client.close.assert_called_once()


def test_retry_exhausted(client, event, monkeypatch):
    monkeypatch.setattr(base.time, "sleep", lambda _: None)
    client.score.side_effect = base.JMRateLimitError(429, {})
    assert Callback("key", "url", space_id=uuid4()).score_event(event) is None
    assert client.score.call_count == 2


def test_bad_event(client):
    assert Callback("key", "url", space_id=uuid4()).score_event({}) is None
    client.score.assert_not_called()


def test_group_creation_failure_does_not_scatter_decisions(client, event):
    client.resolve_agent_space.side_effect = OSError()
    cb = Callback("key", "url", agent_id=uuid4())
    with cb.invocation("group") as task:
        assert task is None
        assert cb.score_event(event) is None
    client.resolve_agent_space.assert_called_once()
    client.score.assert_not_called()


def test_agent_creates_one_task_per_invocation(client, event):
    client.resolve_agent_space.return_value = uuid4()
    client.create_task.side_effect = [uuid4(), uuid4()]
    cb = Callback("key", "url", agent_id=uuid4())
    cb.score_event(event)
    cb.score_event(dict(event))
    assert client.create_task.call_count == 2
    assert client.score.call_args_list[0].kwargs["task_id"] != client.score.call_args_list[1].kwargs["task_id"]


def test_multistep_invocation_groups_events_and_late_reviews(client, event):
    client.resolve_agent_space.return_value = uuid4()
    cb = Callback("key", "url", agent_id=uuid4())
    second = dict(event)
    with cb.invocation("claims", expected_steps=2) as task:
        cb.score_event(event)
        cb.score_event(second)
    cb.verify_event(second, "pass", "review")
    assert client.create_task.call_count == 1
    assert [call.kwargs["task_id"] for call in client.score.call_args_list] == [task, task]
    assert client.verify.call_args.kwargs["task_id"] == task


def test_review_can_replay_after_lost_response(client, event):
    cb = Callback("key", "url", space_id=uuid4())
    cb.score_event(event)
    client.verify.side_effect = [OSError(), None]
    cb.verify_event(event, "pass", "e1")
    cb.verify_event(event, "pass", "e1")
    first, replay = client.verify.call_args_list
    assert first == replay


def test_reference_unique(client, event):
    cb = Callback("key", "url", space_id=uuid4(), task_prefix="job")
    cb.score_event(event)
    cb.score_event(dict(event))
    a, b = client.score.call_args_list
    assert a.args[3] != b.args[3]


@pytest.mark.parametrize("config", [{}, {"space_id": uuid4(), "agent_id": uuid4()},
                                   {"space_id": uuid4(), "task_prefix": "!"}])
def test_configuration(config):
    with pytest.raises(ValueError):
        Callback("key", "url", **config)


def test_sdk_resolves_eval_registry(monkeypatch):
    agent, space = uuid4(), uuid4()
    with base.JMClient(api_key="fixture", base_url="https://jm.test") as jm:
        request = Mock(return_value={"space_id": str(space)})
        monkeypatch.setattr(jm._http, "request", request)
        assert jm.resolve_agent_space(agent) == space
        request.assert_called_once_with("GET", f"/v1/eval-agents/{agent}/space")
