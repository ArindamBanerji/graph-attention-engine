"""Public SDK contract exercised entirely through httpx.MockTransport."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import UUID

import pytest
pytest.importorskip("httpx")
pytest.importorskip("pydantic")
import httpx

from graph_attention_engine.hosted._http import _HTTP
from graph_attention_engine.hosted import JMClient
from graph_attention_engine.hosted.errors import (
    JMAPIError, JMAuthError, JMConflictError, JMConnectionError,
    JMError, JMForbiddenError, JMNotFoundError, JMQuotaError,
    JMRateLimitError, JMServerError, JMTimeoutError, JMValidationError,
)


def transport(server, *, retries=0, key="test-secret") -> _HTTP:
    return _HTTP(key, "https://api.example.test/v1", 2.5, retries)


def test_auth_and_json_headers(server):
    server.queue(body={"ok": True})
    wire = transport(server)
    assert wire.request("POST", "/spaces", json={"name": "pilot"}) == {"ok": True}
    request = server.requests[0]
    assert request.headers["Authorization"] == "Bearer test-secret"
    assert request.headers["Accept"] == "application/json"
    assert request.headers["Content-Type"] == "application/json"
    assert json.loads(request.content) == {"name": "pilot"}
    wire.close()


def test_base_url_and_query_encoding(server):
    server.queue(body={"items": []})
    wire = transport(server)
    wire.request("GET", "/spaces", params={"limit": 7, "cursor": "next / page"})
    assert server.requests[0].url.path == "/v1/spaces"
    assert server.requests[0].url.params["limit"] == "7"
    assert server.requests[0].url.params["cursor"] == "next / page"
    wire.close()


def test_idempotency_header_is_preserved(server):
    server.queue(status=503, body={"code": "busy"})
    server.queue(status=201, body={"receipt_id": "one"})
    wire = transport(server, retries=1)
    assert wire.request("POST", "/spaces/id/score", json={"x": 1},
                        idempotency_key="fixed-key") == {"receipt_id": "one"}
    assert [r.headers["Idempotency-Key"] for r in server.requests] == ["fixed-key"] * 2
    assert [r.content for r in server.requests] == [b'{"x":1}'] * 2
    wire.close()


def test_no_idempotency_header_when_unspecified(server):
    server.queue(body={})
    wire = transport(server)
    wire.request("GET", "/usage")
    assert "Idempotency-Key" not in server.requests[0].headers
    wire.close()


def test_api_key_can_come_from_environment(server, monkeypatch):
    monkeypatch.setenv("JM_API_KEY", "environment-key")
    server.queue(body={})
    wire = _HTTP(None, "https://api.example.test", 2.5, 0)
    wire.request("GET", "/v1/usage")
    assert server.requests[0].headers["Authorization"] == "Bearer environment-key"
    wire.close()


def test_missing_api_key_rejected_before_request(server, monkeypatch):
    monkeypatch.delenv("JM_API_KEY", raising=False)
    with pytest.raises(JMError, match="JM_API_KEY"):
        _HTTP(None, "https://api.example.test", 2.5, 0)
    assert server.requests == []


def test_negative_retry_budget_rejected(server):
    with pytest.raises(ValueError, match="max_retries"):
        transport(server, retries=-1)


@pytest.mark.parametrize("status,error", [
    (401, JMAuthError), (402, JMQuotaError), (403, JMForbiddenError),
    (404, JMNotFoundError), (409, JMConflictError), (422, JMValidationError),
])
def test_specific_http_error_mapping(server, status, error):
    server.queue(status, {"code": "denied", "message": "blocked", "request_id": "body-id"})
    wire = transport(server)
    with pytest.raises(error) as caught:
        wire.request("GET", "/spaces")
    assert caught.value.status == status
    assert caught.value.body["code"] == "denied"
    assert caught.value.request_id == "body-id"
    assert len(server.requests) == 1
    wire.close()


def test_response_request_id_header_wins(server):
    server.queue(409, {"request_id": "body-id"}, {"X-Request-ID": "header-id"})
    wire = transport(server)
    with pytest.raises(JMConflictError) as caught:
        wire.request("POST", "/spaces")
    assert caught.value.request_id == "header-id"
    wire.close()


def test_unclassified_client_error_retains_status(server):
    server.queue(418, {"detail": "teapot"})
    wire = transport(server)
    with pytest.raises(JMAPIError) as caught:
        wire.request("GET", "/spaces")
    assert type(caught.value) is JMAPIError
    assert caught.value.status == 418
    wire.close()


def test_rate_limit_exposes_retry_after(server):
    server.queue(429, {"code": "slow"}, {"Retry-After": "1.25"})
    wire = transport(server)
    with pytest.raises(JMRateLimitError) as caught:
        wire.request("GET", "/spaces")
    assert caught.value.retry_after_seconds == 1.25
    assert caught.value.status == 429
    wire.close()


def test_rate_limit_retries_then_succeeds(server):
    server.queue(429, {"code": "slow"}, {"Retry-After": "0"})
    server.queue(body={"items": []})
    wire = transport(server, retries=1)
    assert wire.request("GET", "/spaces") == {"items": []}
    assert len(server.requests) == 2
    wire.close()


def test_bad_request_is_not_retried(server):
    server.queue(400, {"code": "bad_request"})
    wire = transport(server, retries=2)
    with pytest.raises(JMAPIError) as caught:
        wire.request("POST", "/spaces", json={"name": "invalid"})
    assert caught.value.status == 400
    assert len(server.requests) == 1
    wire.close()


def test_request_timeout_status_is_retried(server):
    server.queue(408, {"code": "timeout"})
    server.queue(body={"ok": True})
    wire = transport(server, retries=1)
    assert wire.request("GET", "/spaces") == {"ok": True}
    assert len(server.requests) == 2
    wire.close()


def test_server_error_exhausts_retry_budget(server):
    server.queue(502, {"code": "upstream"})
    server.queue(503, {"code": "maintenance"})
    wire = transport(server, retries=1)
    with pytest.raises(JMServerError) as caught:
        wire.request("GET", "/usage")
    assert caught.value.status == 503
    assert caught.value.body["code"] == "maintenance"
    assert len(server.requests) == 2
    wire.close()


def test_timeout_is_wrapped_after_retry(server):
    server.fail(httpx.ReadTimeout("slow"))
    server.fail(httpx.ReadTimeout("still slow"))
    wire = transport(server, retries=1)
    with pytest.raises(JMTimeoutError):
        wire.request("GET", "/usage")
    assert len(server.requests) == 2
    wire.close()


def test_connection_error_is_wrapped(server):
    server.fail(httpx.ConnectError("offline"))
    wire = transport(server)
    with pytest.raises(JMConnectionError):
        wire.request("GET", "/usage")
    assert len(server.requests) == 1
    wire.close()


def test_invalid_success_json_is_rejected(server):
    server.replies.append(httpx.Response(200, content=b"not-json"))
    wire = transport(server)
    with pytest.raises(JMError, match="Invalid JSON"):
        wire.request("GET", "/usage")
    wire.close()


def test_success_json_must_be_object(server):
    server.queue(body=[1, 2])
    wire = transport(server)
    with pytest.raises(JMError, match="Unexpected JSON"):
        wire.request("GET", "/usage")
    wire.close()


def test_error_with_invalid_json_retains_response_text(server):
    server.replies.append(httpx.Response(500, content=b"gateway unavailable"))
    wire = transport(server)
    with pytest.raises(JMServerError) as caught:
        wire.request("GET", "/usage")
    assert caught.value.body == {"detail": "gateway unavailable"}
    wire.close()


SPACE = "11111111-1111-4111-8111-111111111111"
RECEIPT = "22222222-2222-4222-8222-222222222222"


def client() -> JMClient:
    return JMClient(api_key="sdk-key", base_url="https://api.example.test", max_retries=0)


def space_body():
    return {"id": SPACE, "config": {"name": "Pilot", "categories": ["review"],
            "actions": ["accept", "reject"], "factors": ["risk"],
            "prior": None, "oracle_policy": "human"}, "revision": 0}


def score_body():
    return {"receipt_id": RECEIPT, "action": "accept",
            "ranked": [{"action": "accept", "probability": 0.75, "distance": 0.2}],
            "confidence": 0.75, "category": "review", "tier": "SHADOW", "revision": 1}


def gate_body():
    return {"category": "review", "verified": 3, "alpha": 0.5, "q": None,
            "signal": 0.1, "theta": None, "status": "OPEN"}


def test_create_space_posts_config_and_returns_typed_space(server):
    server.queue(201, space_body())
    with client() as sdk:
        result = sdk.create_space("Pilot", ["review"], ["accept", "reject"], ["risk"], "human")
    assert result.id == UUID(SPACE)
    assert result.config.actions == ["accept", "reject"]
    request = server.requests[0]
    assert (request.method, request.url.path) == ("POST", "/v1/spaces")
    assert json.loads(request.content) == space_body()["config"]


def test_create_space_rejects_duplicate_axis_before_http(server):
    with client() as sdk, pytest.raises(JMValidationError) as caught:
        sdk.create_space("Pilot", ["review"], ["accept", "accept"], ["risk"], "human")
    assert "distinct" in caught.value.body["detail"]
    assert server.requests == []


def test_list_spaces_decodes_typed_page_and_limit(server):
    server.queue(body={"items": [space_body()], "next_cursor": "next"})
    with client() as sdk:
        page = sdk.list_spaces(limit=7)
    assert page.items[0].id == UUID(SPACE)
    assert page.next_cursor == "next"
    assert server.requests[0].url.params["limit"] == "7"


def test_list_spaces_rejects_invalid_limit_before_http(server):
    with client() as sdk, pytest.raises(JMValidationError) as caught:
        sdk.list_spaces(limit=101)
    assert "limit" in caught.value.body["detail"]
    assert server.requests == []


def test_score_sends_reference_factors_and_fixed_replay_key(server):
    server.queue(201, score_body())
    key = "33333333-3333-4333-8333-333333333333"
    with client() as sdk:
        scored = sdk.score(SPACE, "review", {"risk": 0.4},
                           {"reference_id": "case_7", "reference_tags": ["pilot"]},
                           idempotency_key=key)
    assert scored.receipt_id == UUID(RECEIPT)
    request = server.requests[0]
    assert request.url.path == f"/v1/spaces/{SPACE}/score"
    assert request.headers["Idempotency-Key"] == key
    assert json.loads(request.content) == {"reference": {"reference_id": "case_7",
                                                  "reference_tags": ["pilot"]},
                                           "category": "review", "factors": {"risk": 0.4}}


def test_score_rejects_nan_factor_before_http(server):
    with client() as sdk, pytest.raises(JMValidationError) as caught:
        sdk.score(SPACE, "review", {"risk": float("nan")}, {"reference_id": "case_7"})
    assert "finite" in caught.value.body["detail"]
    assert server.requests == []


@pytest.mark.parametrize("value", [float("inf"), -0.01, 1.01])
def test_score_rejects_nonfinite_or_out_of_range_factor_before_http(server, value):
    with client() as sdk, pytest.raises(JMValidationError) as caught:
        sdk.score(SPACE, "review", {"risk": value}, {"reference_id": "case_7"})
    assert caught.value.status == 422
    assert "factor values" in caught.value.body["detail"]
    assert server.requests == []


def test_score_rejects_65_character_reference_id_before_http(server):
    with client() as sdk, pytest.raises(JMValidationError) as caught:
        sdk.score(SPACE, "review", {"risk": 0.5}, {"reference_id": "x" * 65})
    assert caught.value.status == 422
    assert "reference" in caught.value.body["detail"]
    assert server.requests == []


def test_score_rejects_more_than_five_reference_tags_before_http(server):
    with client() as sdk, pytest.raises(JMValidationError) as caught:
        sdk.score(SPACE, "review", {"risk": 0.5},
                  {"reference_id": "case_7", "reference_tags": [str(i) for i in range(6)]})
    assert caught.value.status == 422
    assert "reference" in caught.value.body["detail"]
    assert server.requests == []


def test_score_generates_uuid_idempotency_key_when_omitted(server):
    server.queue(201, score_body())
    with client() as sdk:
        sdk.score(SPACE, "review", {"risk": 0.5}, {"reference_id": "case_7"})
    generated = server.requests[0].headers["Idempotency-Key"]
    assert str(UUID(generated)) == generated


def test_verify_posts_observation_and_decodes_verdict(server):
    server.queue(body={"receipt_id": RECEIPT, "evidence_id": "ev_7", "verdict": "CONFIRM",
                       "resolved_action": "accept", "gate": gate_body(),
                       "learned": True, "revision": 2})
    observed = datetime(2026, 12, 4, 10, tzinfo=timezone.utc)
    with client() as sdk:
        result = sdk.verify(SPACE, RECEIPT, "ev_7", observed, "accept",
                            factors={"risk": 0.6})
    assert result.verdict == "CONFIRM" and result.learned is True
    request = server.requests[0]
    assert request.url.path == f"/v1/spaces/{SPACE}/verify"
    assert json.loads(request.content)["observed_at"] == observed.isoformat()
    assert json.loads(request.content)["factors"] == {"risk": 0.6}


def test_verify_rejects_naive_observation_before_http(server):
    with client() as sdk, pytest.raises(JMValidationError) as caught:
        sdk.verify(SPACE, RECEIPT, "ev_7", datetime(2026, 12, 4), "accept")
    assert "timezone-aware" in caught.value.body["detail"]
    assert server.requests == []


def test_verify_passes_signed_evidence_without_modification(server):
    server.queue(body={"receipt_id": RECEIPT, "evidence_id": "ev_7", "verdict": "NO_LABEL",
                       "resolved_action": None, "gate": gate_body(),
                       "learned": False, "revision": 1})
    evidence = {"key_id": "oracle_1", "state": "pending",
                "successful_action": None, "signature": "a" * 128}
    with client() as sdk:
        result = sdk.verify(SPACE, RECEIPT, "ev_7",
                            datetime(2026, 12, 4, tzinfo=timezone.utc), "accept",
                            signed_evidence=evidence)
    assert result.verdict == "NO_LABEL"
    assert json.loads(server.requests[0].content)["signed_evidence"] == evidence


def test_get_gate_returns_categories_and_revision(server):
    server.queue(body={"revision": 3, "categories": [gate_body()]})
    with client() as sdk:
        gate = sdk.gate(SPACE)
    assert gate.revision == 3 and gate.categories[0].status == "OPEN"
    assert server.requests[0].url.path == f"/v1/spaces/{SPACE}/gate"


def test_get_jev_decodes_nullable_metrics(server):
    server.queue(body={"scored": 4, "paired": 1, "coverage": 0.25,
                       "cold_accuracy": None, "learned_accuracy": None,
                       "delta": None, "catchup_n": None})
    with client() as sdk:
        jev = sdk.jev(SPACE)
    assert jev.scored == 4 and jev.coverage == 0.25 and jev.delta is None
    assert server.requests[0].url.path == f"/v1/spaces/{SPACE}/jev"


def test_list_spaces_sends_cursor(server):
    server.queue(body={"items": [], "next_cursor": "later"})
    with client() as sdk:
        page = sdk.list_spaces(limit=12, cursor="after one")
    assert page.items == [] and page.next_cursor == "later"
    request = server.requests[0]
    assert request.url.path == "/v1/spaces"
    assert request.url.params["limit"] == "12"
    assert request.url.params["cursor"] == "after one"


def test_list_spaces_rejects_empty_cursor_before_http(server):
    with client() as sdk, pytest.raises(JMValidationError) as caught:
        sdk.list_spaces(cursor="")
    assert "cursor" in caught.value.body["detail"]
    assert server.requests == []


def test_jev_falls_back_to_report_after_forbidden(server):
    body = {"scored": 4, "paired": 1, "coverage": 0.25,
            "cold_accuracy": None, "learned_accuracy": None,
            "delta": None, "catchup_n": None}
    server.queue(403, {"code": "forbidden"})
    server.queue(body=body)
    with client() as sdk:
        result = sdk.jev(SPACE)
    assert result.paired == 1
    assert [r.url.path for r in server.requests] == [
        f"/v1/spaces/{SPACE}/jev", f"/v1/spaces/{SPACE}/jev/report"]


def test_jev_report_fallback_preserves_second_error(server):
    server.queue(403, {"code": "forbidden"})
    server.queue(404, {"code": "missing"})
    with client() as sdk, pytest.raises(JMNotFoundError) as caught:
        sdk.jev(SPACE)
    assert caught.value.status == 404
    assert len(server.requests) == 2


def test_usage_decodes_typed_monthly_counts(server):
    server.queue(body={"month": "2026-12-01", "plan": "builder", "scored": 9,
                       "verified": 3, "quota": 1000, "accrued_usd": "1.25"})
    with client() as sdk:
        usage = sdk.usage()
    assert usage.scored == 9 and usage.verified == 3
    assert usage.accrued_usd == "1.25"
    assert server.requests[0].url.path == "/v1/usage"
