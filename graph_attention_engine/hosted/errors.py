"""Public SDK exceptions with HTTP response context."""
from __future__ import annotations

from typing import Any


class JMError(Exception):
    """Base SDK exception."""


class JMAPIError(JMError):
    def __init__(self, status: int, body: Any, request_id: str | None = None) -> None:
        self.status = status
        self.body = body
        self.request_id = request_id
        super().__init__(f"jm-service returned HTTP {status}")


class JMAuthError(JMAPIError):
    pass


class JMQuotaError(JMAPIError):
    pass


class JMForbiddenError(JMAPIError):
    pass


class JMNotFoundError(JMAPIError):
    pass


class JMConflictError(JMAPIError):
    pass


class JMValidationError(JMAPIError):
    def __init__(self, status: int = 422, body: Any = None, request_id: str | None = None) -> None:
        super().__init__(status, body, request_id)


class JMRateLimitError(JMAPIError):
    def __init__(self, status: int, body: Any, request_id: str | None = None,
                 retry_after_seconds: float | None = None) -> None:
        self.retry_after_seconds = retry_after_seconds
        super().__init__(status, body, request_id)


class JMServerError(JMAPIError):
    pass


class JMConnectionError(JMError):
    pass


class JMTimeoutError(JMError):
    pass
