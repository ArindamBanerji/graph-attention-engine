"""Public import path and hosted callback contract."""

from types import SimpleNamespace
from uuid import UUID

import pytest
from langchain_core.callbacks import BaseCallbackHandler

from graph_attention_engine.integrations.langchain import JudgmentMemoryCallback


AXES = dict(categories=["routing"], actions=["use", "skip"], factors=["confidence"])
SPACE = UUID("00000000-0000-0000-0000-000000000001")
RECEIPT = UUID("00000000-0000-0000-0000-000000000002")


class Client:
    def __init__(self):
        self.scores = []
        self.verifications = []

    def score(self, *args):
        self.scores.append(args)
        return SimpleNamespace(receipt_id=RECEIPT, action="skip")

    def verify(self, *args):
        self.verifications.append(args)
        return SimpleNamespace(verdict="CONFIRM")

    def gate(self, space):
        assert space == SPACE
        return SimpleNamespace(categories=[SimpleNamespace(category="routing", status="OPEN")])


def test_public_callback_import():
    assert JudgmentMemoryCallback.__name__ == "JudgmentMemoryCallback"


def test_public_callback_instantiation():
    callback = JudgmentMemoryCallback(**AXES)
    assert callback.categories == ["routing"]


def test_public_callback_subclasses_langchain_handler():
    callback = JudgmentMemoryCallback(**AXES)
    assert isinstance(callback, BaseCallbackHandler)


def test_public_callback_status_shape():
    callback = JudgmentMemoryCallback(**AXES)
    assert callback.status()["decisions"] == 0
    assert "conservation" in callback.status()


def test_verify_requires_a_score():
    with pytest.raises(ValueError, match="no decisions"):
        JudgmentMemoryCallback(**AXES).verify(correct=True)


def test_hosted_score_verify_and_gate():
    client = Client()
    callback = JudgmentMemoryCallback(**AXES, client=client, space_id=SPACE)
    callback.on_agent_action(SimpleNamespace(tool="search", tool_input="find item"))
    assert callback.status()["decisions"] == 1
    assert client.scores[0][0] == SPACE
    with pytest.raises(ValueError, match="evidence_id"):
        callback.verify()
    result = callback.verify(evidence_id="ev_1")
    assert result.verdict == "CONFIRM"
    assert client.verifications[0][1] == RECEIPT
    assert callback.gate("routing")


def test_verify_uses_hosted_receipt_action_when_local_choice_differs():
    client = Client()
    callback = JudgmentMemoryCallback(**AXES, client=client, space_id=SPACE)
    callback.on_tool_start({"name": "search"}, "find item")
    assert callback._decisions[-1]["action"] == "use"

    callback.verify(evidence_id="ev_disagreement")

    space, receipt, evidence, _, executed = client.verifications[0]
    assert (space, receipt, evidence, executed) == (SPACE, RECEIPT, "ev_disagreement", "skip")


def test_verify_preserves_explicit_hosted_action_override():
    client = Client()
    callback = JudgmentMemoryCallback(**AXES, client=client, space_id=SPACE)
    callback.on_tool_start({"name": "search"}, "find item")
    callback.verify(gt_action="use", evidence_id="ev_override")
    assert client.verifications[0][-1] == "use"
