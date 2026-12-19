"""Public LangChain callback backed by GAE's existing local learning loop."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from gae.integrations.langchain import JudgmentMemoryCallback as LocalCallback
if TYPE_CHECKING:
    from graph_attention_engine.hosted.client import JMClient


class JudgmentMemoryCallback(LocalCallback):
    """Score tool calls locally or against a hosted JM space.

    Hosted verification requires an evidence identifier from the application.
    """

    def __init__(
        self,
        categories: list[str],
        actions: list[str],
        factors: list[str],
        state_path: str | Path | None = None,
        *,
        client: JMClient | None = None,
        api_key: str | None = None,
        space_id: str | UUID | None = None,
        **kwargs: Any,
    ) -> None:
        if client is not None and api_key is not None:
            raise ValueError("provide client or api_key")
        if space_id is not None and state_path is not None:
            raise ValueError("state_path is for local mode")
        if (client is not None or api_key is not None) and space_id is None:
            raise ValueError("space_id is required for hosted mode")
        super().__init__(categories, actions, factors, state_path=state_path, **kwargs)
        if space_id is not None and client is None:
            from graph_attention_engine.hosted.client import JMClient

            client = JMClient(api_key=api_key)
        self.client = client
        self.space_id = space_id
        self._receipts: dict[str, tuple[UUID, str]] = {}

    def on_tool_start(self, serialized: dict[str, Any], input_str: str, **kwargs: Any) -> None:
        with self._lock:
            super().on_tool_start(serialized, input_str, **kwargs)
            decision = self._decisions[-1]
        if self.client is None:
            return
        assert self.space_id is not None
        receipt = self.client.score(
            self.space_id,
            decision["category"],
            dict(zip(self.factors, decision["factors"])),
            {"reference_id": decision["id"]},
        )
        self._receipts[decision["id"]] = (receipt.receipt_id, receipt.action)

    def on_agent_action(self, action: Any, **kwargs: Any) -> None:
        """Record an agent tool choice when the agent action hook is used."""
        self.on_tool_start({"name": str(action.tool)}, str(action.tool_input), **kwargs)

    def verify(
        self,
        decision_id: str = "last",
        correct: bool = True,
        gt_action: str | int | None = None,
        *,
        evidence_id: str | None = None,
    ) -> Any:
        if self.client is None:
            return super().verify(decision_id, correct, gt_action)
        assert self.space_id is not None
        decision = self._resolve_decision(decision_id)
        if decision["verified"]:
            raise ValueError("decision has already been verified")
        if evidence_id is None:
            raise ValueError("hosted verification requires evidence_id")
        action_index = self._action_index(gt_action)
        if not correct and action_index is None:
            raise ValueError("incorrect hosted outcomes require gt_action")
        receipt_id, hosted_action = self._receipts[decision["id"]]
        executed_action = self.actions[action_index] if action_index is not None else hosted_action
        result = self.client.verify(
            self.space_id,
            receipt_id,
            evidence_id,
            datetime.now(timezone.utc),
            executed_action,
        )
        decision["verified"] = True
        decision["correct"] = correct
        return result

    def gate(self, category: str) -> bool:
        if category not in self.categories:
            raise ValueError(f"unknown category: {category}")
        if self.client is not None:
            assert self.space_id is not None
            return any(item.category == category and item.status == "OPEN"
                       for item in self.client.gate(self.space_id).categories)
        return self.status()["conservation"] == "GREEN"
