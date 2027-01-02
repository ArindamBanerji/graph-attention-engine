"""Thin package wrapper around GAE's public Judgment Memory callback."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence, Union
from uuid import UUID

from graph_attention_engine.hosted.client import JMClient
from graph_attention_engine.integrations.langchain import (
    JudgmentMemoryCallback as _JudgmentMemoryCallback,
)


class JudgmentEvalsCallback(_JudgmentMemoryCallback):
    """Expose GAE's LangChain callback under the standalone JE package name.

    Scoring, tool hooks, verification behavior and local persistence remain
    implemented by GAE. This wrapper adds the hosted client's ``base_url``
    option so a caller can target a compatible JM deployment.
    """

    def __init__(
        self,
        categories: Optional[Sequence[str]] = None,
        actions: Optional[Sequence[str]] = None,
        factors: Optional[Sequence[str]] = None,
        state_path: Optional[Union[str, Path]] = None,
        *,
        api_key: Optional[str] = None,
        space_id: Optional[Union[str, UUID]] = None,
        base_url: Optional[str] = None,
        client: Any = None,
        **kwargs: Any,
    ) -> None:
        if base_url is not None and client is not None:
            raise ValueError("provide base_url or client, not both")
        owned_client: Optional[JMClient] = None
        if base_url is not None:
            if api_key is None:
                raise ValueError("api_key is required when base_url is provided")
            if space_id is None:
                raise ValueError("space_id is required for hosted mode")
            owned_client = JMClient(api_key=api_key, base_url=base_url)
            client = owned_client
            api_key = None

        super().__init__(
            list(categories or ["default"]),
            list(actions or ["pass", "review"]),
            list(factors or ["quality"]),
            state_path=state_path,
            client=client,
            api_key=api_key,
            space_id=space_id,
            **kwargs,
        )
        self._owned_client = owned_client

    def close(self) -> None:
        """Close a hosted client created by this wrapper."""
        if self._owned_client is not None:
            self._owned_client.close()
            self._owned_client = None

    def __enter__(self) -> "JudgmentEvalsCallback":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


# Keep the existing class name available for callers migrating from GAE.
JudgmentMemoryCallback = JudgmentEvalsCallback

__all__ = ["JudgmentEvalsCallback", "JudgmentMemoryCallback"]
