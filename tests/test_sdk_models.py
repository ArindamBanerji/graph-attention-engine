"""Hosted SDK compatibility with current and legacy jm-service responses."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import UUID

import pytest

pytest.importorskip("httpx")
pytest.importorskip("pydantic")
from pydantic import ValidationError

from graph_attention_engine.hosted import GateView, Page, Score, Space, Usage, Verification
from tests.test_hosted.conftest import server as server
from tests.test_hosted.test_client import RECEIPT, SPACE, client, gate_body, score_body, space_body

OBSERVED = datetime(2026, 12, 5, 10, tzinfo=timezone.utc)


def create_space(server, response) -> Space:
    server.queue(201, response)
    with client() as sdk:
        return sdk.create_space("Pilot", ["review"], ["accept", "reject"], ["risk"], "human")


def score(server, response) -> Score:
    server.queue(201, response)
    with client() as sdk:
        return sdk.score(SPACE, "review", {"risk": 0.4}, {"reference_id": "case_7"})


def gate(server, response) -> GateView:
    server.queue(body=response)
    with client() as sdk:
        return sdk.gate(SPACE)


def verification_body():
    return {"receipt_id": RECEIPT, "evidence_id": "ev_7", "verdict": "CONFIRM",
            "resolved_action": "accept", "gate": gate_body(), "learned": True, "revision": 2}


def verify(server, response) -> Verification:
    server.queue(body=response)
    with client() as sdk:
        return sdk.verify(SPACE, RECEIPT, "ev_7", OBSERVED, "accept")


def usage(server, plan: str) -> Usage:
    server.queue(body={"month": "2026-12-01", "plan": plan, "scored": 9,
                       "verified": 3, "quota": 1000, "accrued_usd": "0.00"})
    with client() as sdk:
        return sdk.usage()


def test_space_ignores_unknown_fields(server):
    body = space_body()
    result = create_space(server, {**body, "future_space_field": 17})
    assert result.model_dump(mode="json") == {**body, "config": {**body["config"], "evidence_policy": "reported"}}


def test_score_ignores_unknown_fields(server):
    body = score_body()
    result = score(server, {**body, "future_score_field": {"value": 0.5}})
    assert result.model_dump(mode="json") == body


def test_gate_view_ignores_unknown_fields(server):
    result = gate(server, {"revision": 3, "categories": [gate_body()], "future_gate_field": True})
    assert result.revision == 3 and result.categories[0].status == "OPEN"
    assert "future_gate_field" not in result.model_dump()


@pytest.mark.parametrize("policy", ["reported", "attested_only"])
def test_space_config_parses_evidence_policy(server, policy):
    body = space_body()
    body["config"]["evidence_policy"] = policy
    assert create_space(server, body).config.evidence_policy == policy


def test_space_config_defaults_to_reported(server):
    assert create_space(server, space_body()).config.evidence_policy == "reported"


def test_space_config_rejects_invalid_policy(server):
    body = space_body()
    body["config"]["evidence_policy"] = "invalid"
    with pytest.raises(ValidationError) as error:
        create_space(server, body)
    assert error.value.errors()[0]["loc"] == ("config", "evidence_policy")
    assert error.value.errors()[0]["type"] == "literal_error"


@pytest.mark.parametrize("source", ["reported", "attested"])
def test_verification_parses_evidence_source(server, source):
    assert verify(server, {**verification_body(), "evidence_source": source}).evidence_source == source


def test_verification_defaults_to_unknown_source(server):
    assert verify(server, verification_body()).evidence_source is None


def test_verification_rejects_invalid_source(server):
    with pytest.raises(ValidationError) as error:
        verify(server, {**verification_body(), "evidence_source": "invalid"})
    assert error.value.errors()[0]["loc"] == ("evidence_source",)
    assert error.value.errors()[0]["type"] == "literal_error"


@pytest.mark.parametrize("basis,reported,attested", [
    ("reported", 5, 0), ("attested", 0, 3), ("mixed", 2, 3),
])
def test_gate_parses_evidence_breakdown(server, basis, reported, attested):
    category = {**gate_body(), "verified": reported + attested, "evidence_basis": basis,
                "reported_count": reported, "attested_count": attested}
    item = gate(server, {"revision": 3, "categories": [category]}).categories[0]
    assert (item.evidence_basis, item.reported_count, item.attested_count) == (basis, reported, attested)


def test_gate_defaults_when_evidence_fields_are_absent(server):
    item = gate(server, {"revision": 3, "categories": [gate_body()]}).categories[0]
    assert (item.evidence_basis, item.reported_count, item.attested_count) == (None, 0, 0)


def test_gate_view_preserves_evidence_per_category(server):
    first = {**gate_body(), "evidence_basis": "reported", "reported_count": 3, "attested_count": 0}
    second = {**gate_body(), "category": "audit", "evidence_basis": "attested",
              "reported_count": 0, "attested_count": 3}
    view = gate(server, {"revision": 4, "categories": [first, second]})
    assert view.model_dump() == {"revision": 4, "categories": [first, second]}


def test_gate_rejects_invalid_evidence_basis(server):
    with pytest.raises(ValidationError) as error:
        gate(server, {"revision": 1, "categories": [{**gate_body(), "evidence_basis": "invalid"}]})
    assert error.value.errors()[0]["loc"] == ("categories", 0, "evidence_basis")
    assert error.value.errors()[0]["type"] == "literal_error"


@pytest.mark.parametrize("plan", ["free", "pro", "scale", "explorer", "volume", "volume_full", "enterprise"])
def test_usage_accepts_current_and_legacy_plans(server, plan):
    assert usage(server, plan).plan == plan


def test_client_create_space_reads_server_policy(server):
    body = space_body()
    body["config"]["evidence_policy"] = body["evidence_policy"] = "attested_only"
    result = create_space(server, body)
    assert (result.id, result.config.evidence_policy) == (UUID(SPACE), "attested_only")
    request, = server.requests
    assert (request.method, request.url.path) == ("POST", "/v1/spaces")
    assert json.loads(request.content) == space_body()["config"]


def test_client_score_parses_new_fields_in_ranked_response(server):
    body = score_body()
    body["ranked"][0]["future_rank_field"] = 42
    result = score(server, body)
    assert result.ranked[0].model_dump() == score_body()["ranked"][0]
    request, = server.requests
    assert (request.method, request.url.path) == ("POST", f"/v1/spaces/{SPACE}/score")
    assert json.loads(request.content)["reference"]["reference_id"] == "case_7"


def test_client_verify_reads_reported_source(server):
    result = verify(server, {**verification_body(), "evidence_source": "reported"})
    assert result.receipt_id == UUID(RECEIPT) and result.evidence_source == "reported"
    request, = server.requests
    assert (request.method, request.url.path) == ("POST", f"/v1/spaces/{SPACE}/verify")
    assert json.loads(request.content)["observed_at"] == OBSERVED.isoformat()


def test_client_gate_reads_basis_and_counts(server):
    category = {**gate_body(), "evidence_basis": "mixed", "reported_count": 1, "attested_count": 2}
    result = gate(server, {"revision": 2, "categories": [category]})
    assert result.categories[0].model_dump() == category
    request, = server.requests
    assert (request.method, request.url.path) == ("GET", f"/v1/spaces/{SPACE}/gate")


def test_client_usage_reads_free_plan(server):
    result = usage(server, "free")
    assert result.plan == "free" and result.scored == 9
    request, = server.requests
    assert (request.method, request.url.path) == ("GET", "/v1/usage")


def test_legacy_space_page_defaults_nested_policy(server):
    server.queue(body={"items": [space_body()], "next_cursor": None})
    with client() as sdk:
        page = sdk.list_spaces()
    assert isinstance(page, Page)
    assert page.items[0].config.evidence_policy == "reported"
    assert page.items[0].config.actions == ["accept", "reject"]


def test_legacy_verification_defaults_nested_gate_and_source(server):
    result = verify(server, verification_body())
    assert result.verdict == "CONFIRM" and result.evidence_source is None
    assert (result.gate.evidence_basis, result.gate.reported_count, result.gate.attested_count) == (None, 0, 0)


def test_legacy_builder_usage(server):
    result = usage(server, "builder")
    assert (result.plan, result.month.isoformat(), result.verified) == ("builder", "2026-12-01", 3)
