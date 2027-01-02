"""Optional framework integrations for GAE Judgment Memory."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gae.integrations.langsmith_eval import JudgmentEvaluator
    from gae.integrations.ragas_eval import RagasJEAdapter

__all__ = ["JudgmentEvaluator", "RagasJEAdapter"]


def __getattr__(name: str) -> Any:
    if name == "JudgmentEvaluator":
        from gae.integrations.langsmith_eval import JudgmentEvaluator

        return JudgmentEvaluator
    if name == "RagasJEAdapter":
        from gae.integrations.ragas_eval import RagasJEAdapter

        return RagasJEAdapter
    raise AttributeError(name)

