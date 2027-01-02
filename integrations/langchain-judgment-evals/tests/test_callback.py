from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID

import pytest
from langchain_core.callbacks import BaseCallbackHandler

from langchain_judgment_evals import JudgmentEvalsCallback


SPACE_ID = UUID("00000000-0000-0000-0000-000000000001")
RECEIPT_ID = UUID("00000000-0000-0000-0000-000000000002")


class FakeClient:
    def __init__(self) -> None:
        self.scores: list[tuple[object, ...]] = []
        self.verifications: list[tuple[object, ...]] = []
        self.closed = False

    def score(self, *args: object) -> SimpleNamespace:
        self.scores.append(args)
        return SimpleNamespace(receipt_id=RECEIPT_ID, action="pass")

    def verify(self, *args: object) -> SimpleNamespace:
        self.verifications.append(args)
        return SimpleNamespace(verdict="CONFIRM")

    def close(self) -> None:
        self.closed = True


def test_callback_instantiation_and_handler_contract() -> None:
    callback = JudgmentEvalsCallback()

    assert isinstance(callback, BaseCallbackHandler)
    assert callback.categories == ["default"]
    assert callback.actions == ["pass", "review"]
    assert callback.factors == ["quality"]


def test_hosted_score_and_verify_calls_are_forwarded() -> None:
    client = FakeClient()
    callback = JudgmentEvalsCallback(
        categories=["routing"],
        actions=["pass", "review"],
        factors=["quality"],
        client=client,
        space_id=SPACE_ID,
    )

    callback.on_tool_start({"name": "search"}, "find the record")
    result = callback.verify(evidence_id="review-001")

    assert result.verdict == "CONFIRM"
    assert client.scores[0][0] == SPACE_ID
    assert client.scores[0][1] == "routing"
    assert client.verifications[0][1] == RECEIPT_ID
    assert client.verifications[0][-1] == "pass"


def test_base_url_builds_and_closes_owned_client(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeClient()
    created: list[tuple[object, ...]] = []

    class ClientFactory:
        def __init__(self, *args: object, **kwargs: object) -> None:
            created.append((args, kwargs))

        def score(self, *args: object) -> SimpleNamespace:
            return client.score(*args)

        def close(self) -> None:
            client.close()

    monkeypatch.setattr("langchain_judgment_evals.callback.JMClient", ClientFactory)
    with JudgmentEvalsCallback(
        api_key="jm-test-key",
        space_id=SPACE_ID,
        base_url="https://example.test/jm",
    ):
        pass

    assert created == [((), {"api_key": "jm-test-key", "base_url": "https://example.test/jm"})]
    assert client.closed


def test_hosted_configuration_errors_are_clear() -> None:
    with pytest.raises(ValueError, match="space_id is required"):
        JudgmentEvalsCallback(api_key="jm-test-key")

    with pytest.raises(ValueError, match="api_key is required"):
        JudgmentEvalsCallback(space_id=SPACE_ID, base_url="https://example.test/jm")


def test_client_and_base_url_cannot_be_combined() -> None:
    with pytest.raises(ValueError, match="base_url or client"):
        JudgmentEvalsCallback(
            client=FakeClient(),
            space_id=SPACE_ID,
            base_url="https://example.test/jm",
        )
