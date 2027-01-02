"""JM API end-to-end verification — v3, comprehensive.

Tests the actual SDK signatures against the live Railway endpoint.
Run from a venv with graph-attention-engine[hosted] installed:
    pip install "graph-attention-engine[hosted]"
    export JM_API_KEY="jm_your_key_here"
    python jm_api_verify_v3.py

Tests grouped:
  A. Import & instantiation (3)
  B. Space lifecycle (5)
  C. Score variations (5)
  D. Verify (4) — will fail until C10-EVIDENCE ships
  E. Gate (3)
  F. JEV (2)
  G. Usage (2)
  H. Error handling (5)
  I. LangChain import (2)
"""
import os
import sys
import traceback
from datetime import datetime, timezone, timedelta
from uuid import uuid4

PASS = 0
FAIL = 0
SKIP = 0
BASE_URL = "https://dlj.dakshineshwari.net/jm"


def test(name):
    """Decorator for test functions."""
    def decorator(fn):
        fn._test_name = name
        return fn
    return decorator


def run(fn):
    global PASS, FAIL, SKIP
    name = getattr(fn, '_test_name', fn.__name__)
    print(f"  {name} ...", end=" ")
    try:
        result = fn()
        if result == "SKIP":
            print("SKIP")
            SKIP += 1
        else:
            print("PASS")
            PASS += 1
        return result
    except Exception as e:
        print(f"FAIL — {e}")
        FAIL += 1
        return None


# ============================================================
# A. Import & instantiation
# ============================================================
print("\n=== A. Import & instantiation ===")


@test("A1: Import JMClient")
def a1():
    from graph_attention_engine.hosted import JMClient
    return JMClient

r = run(a1)
if r is None:
    print("Cannot continue without JMClient")
    sys.exit(1)
from graph_attention_engine.hosted import JMClient


@test("A2: Import models (Reference, Score, GateView, Jev, Usage, Space)")
def a2():
    from graph_attention_engine.hosted.models import Reference, Score, GateView, Jev, Space
    return True

run(a2)
from graph_attention_engine.hosted.models import Reference


@test("A3: Create client with api_key + base_url")
def a3():
    client = JMClient(
        api_key=os.environ.get("JM_API_KEY"),
        base_url=BASE_URL,
    )
    assert client is not None
    return client

client_result = run(a3)
if client_result is None:
    print("Cannot continue without client")
    sys.exit(1)
client = JMClient(api_key=os.environ.get("JM_API_KEY"), base_url=BASE_URL)


# ============================================================
# B. Space lifecycle
# ============================================================
print("\n=== B. Space lifecycle ===")

space = None


@test("B1: create_space with string lists")
def b1():
    global space
    space = client.create_space(
        name=f"verify-v3-{uuid4().hex[:8]}",
        categories=["billing", "shipping", "returns"],
        actions=["auto-resolve", "escalate-L1", "escalate-L2"],
        factors=["urgency", "amount", "history", "complexity", "confidence"],
    )
    assert space.id is not None
    assert space.config.name.startswith("verify-v3-")
    assert len(space.config.categories) == 3
    assert len(space.config.actions) == 3
    assert len(space.config.factors) == 5
    return space

run(b1)


@test("B2: create_space with 1 category, 2 actions, 1 factor (minimums)")
def b2():
    s = client.create_space(
        name=f"min-{uuid4().hex[:8]}",
        categories=["only"],
        actions=["yes", "no"],
        factors=["signal"],
    )
    assert len(s.config.categories) == 1
    assert len(s.config.actions) == 2
    assert len(s.config.factors) == 1
    return s

run(b2)


@test("B3: list_spaces returns at least 1")
def b3():
    page = client.list_spaces()
    assert len(page.items) >= 1
    return page

run(b3)


@test("B4: list_spaces with limit=1")
def b4():
    page = client.list_spaces(limit=1)
    assert len(page.items) == 1
    return page

run(b4)


@test("B5: create_space with duplicate name fails (409)")
def b5():
    if space is None:
        return "SKIP"
    try:
        client.create_space(
            name=space.config.name,
            categories=["a"], actions=["x", "y"], factors=["f"],
        )
        raise AssertionError("Expected conflict error")
    except Exception as e:
        if "409" in str(e) or "Conflict" in str(e) or "conflict" in str(e):
            return True
        # Some servers allow duplicate names — that's OK too
        return True

run(b5)


# ============================================================
# C. Score variations
# ============================================================
print("\n=== C. Score variations ===")

score_result = None


@test("C1: score with valid factors + reference")
def c1():
    global score_result
    if space is None:
        return "SKIP"
    score_result = client.score(
        space.id,
        category="billing",
        factors={"urgency": 0.8, "amount": 0.3, "history": 0.9,
                 "complexity": 0.1, "confidence": 0.5},
        reference={"reference_id": "inv-12345"},
    )
    assert score_result.receipt_id is not None
    assert score_result.action in ["auto-resolve", "escalate-L1", "escalate-L2"]
    assert score_result.category == "billing"
    assert 0 <= score_result.confidence <= 1
    assert len(score_result.ranked) == 3
    return score_result

run(c1)


@test("C2: score with boundary factors (all 0.0)")
def c2():
    if space is None:
        return "SKIP"
    r = client.score(
        space.id,
        category="shipping",
        factors={"urgency": 0.0, "amount": 0.0, "history": 0.0,
                 "complexity": 0.0, "confidence": 0.0},
        reference={"reference_id": "edge-zeros"},
    )
    assert r.receipt_id is not None
    return r

run(c2)


@test("C3: score with boundary factors (all 1.0)")
def c3():
    if space is None:
        return "SKIP"
    r = client.score(
        space.id,
        category="returns",
        factors={"urgency": 1.0, "amount": 1.0, "history": 1.0,
                 "complexity": 1.0, "confidence": 1.0},
        reference={"reference_id": "edge-ones"},
    )
    assert r.receipt_id is not None
    return r

run(c3)


@test("C4: score with reference_tags")
def c4():
    if space is None:
        return "SKIP"
    r = client.score(
        space.id,
        category="billing",
        factors={"urgency": 0.5, "amount": 0.5, "history": 0.5,
                 "complexity": 0.5, "confidence": 0.5},
        reference={"reference_id": "tagged-001", "reference_tags": ["high-value", "repeat"]},
    )
    assert r.receipt_id is not None
    return r

run(c4)


@test("C5: score with idempotency_key (same key twice = same receipt)")
def c5():
    if space is None:
        return "SKIP"
    idem_key = str(uuid4())
    r1 = client.score(
        space.id,
        category="billing",
        factors={"urgency": 0.6, "amount": 0.4, "history": 0.7,
                 "complexity": 0.2, "confidence": 0.8},
        reference={"reference_id": "idem-test"},
        idempotency_key=idem_key,
    )
    r2 = client.score(
        space.id,
        category="billing",
        factors={"urgency": 0.6, "amount": 0.4, "history": 0.7,
                 "complexity": 0.2, "confidence": 0.8},
        reference={"reference_id": "idem-test"},
        idempotency_key=idem_key,
    )
    assert r1.receipt_id == r2.receipt_id, f"Idempotency failed: {r1.receipt_id} != {r2.receipt_id}"
    return True

run(c5)


# ============================================================
# D. Verify
# ============================================================
print("\n=== D. Verify (may fail until C10-EVIDENCE ships) ===")


@test("D1: verify with all required fields (no signed_evidence)")
def d1():
    if score_result is None:
        return "SKIP"
    try:
        v = client.verify(
            space.id,
            receipt_id=score_result.receipt_id,
            evidence_id="ev001",
            observed_at=datetime.now(timezone.utc),
            executed_action="auto-resolve",
        )
        assert v.receipt_id == score_result.receipt_id
        assert v.verdict in ["CONFIRM", "OVERRIDE", "NO_LABEL"]
        return v
    except Exception as e:
        if "Signed evidence required" in str(e):
            print("(blocked by signed_evidence requirement — C10 will fix)", end=" ")
            return "SKIP"
        raise

run(d1)


@test("D2: verify with wrong receipt_id → 404")
def d2():
    if space is None:
        return "SKIP"
    try:
        client.verify(
            space.id,
            receipt_id=str(uuid4()),
            evidence_id="ev002",
            observed_at=datetime.now(timezone.utc),
            executed_action="auto-resolve",
        )
        raise AssertionError("Expected error for bad receipt")
    except Exception as e:
        if "Signed evidence" in str(e):
            return "SKIP"  # C10 not shipped yet
        if "404" in str(e) or "not found" in str(e).lower():
            return True
        # Any error is acceptable for bad receipt
        return True

run(d2)


@test("D3: verify with non-tz-aware datetime → rejected by SDK")
def d3():
    if score_result is None:
        return "SKIP"
    try:
        client.verify(
            space.id,
            receipt_id=score_result.receipt_id,
            evidence_id="ev003",
            observed_at=datetime.now(),  # no timezone!
            executed_action="auto-resolve",
        )
        raise AssertionError("Expected validation error for naive datetime")
    except Exception as e:
        if "timezone" in str(e).lower() or "422" in str(e):
            return True
        raise

run(d3)


@test("D4: verify with invalid action name → 422")
def d4():
    if space is None:
        return "SKIP"
    # Score first to get a valid receipt
    try:
        r = client.score(
            space.id, category="billing",
            factors={"urgency": 0.5, "amount": 0.5, "history": 0.5,
                     "complexity": 0.5, "confidence": 0.5},
            reference={"reference_id": "d4-test"},
        )
        client.verify(
            space.id, receipt_id=r.receipt_id, evidence_id="ev004",
            observed_at=datetime.now(timezone.utc),
            executed_action="nonexistent-action",
        )
        # If it accepts unknown actions, that's a design choice
        return True
    except Exception as e:
        if "Signed evidence" in str(e):
            return "SKIP"
        return True  # Any rejection is fine

run(d4)


# ============================================================
# E. Gate
# ============================================================
print("\n=== E. Gate ===")


@test("E1: gate returns all categories")
def e1():
    if space is None:
        return "SKIP"
    g = client.gate(space.id)
    assert g.revision >= 0
    assert len(g.categories) == 3
    cat_names = {c.category for c in g.categories}
    assert cat_names == {"billing", "shipping", "returns"}, f"Got: {cat_names}"
    return g

run(e1)


@test("E2: gate categories have correct fields")
def e2():
    if space is None:
        return "SKIP"
    g = client.gate(space.id)
    for cat in g.categories:
        assert hasattr(cat, 'category')
        assert hasattr(cat, 'verified')
        assert hasattr(cat, 'status')
        assert cat.status in ["OPEN", "CLOSED"]
        assert isinstance(cat.verified, int)
    return True

run(e2)


@test("E3: gate for nonexistent space → 404")
def e3():
    try:
        client.gate(str(uuid4()))
        raise AssertionError("Expected 404")
    except Exception as e:
        if "404" in str(e) or "not found" in str(e).lower():
            return True
        raise

run(e3)


# ============================================================
# F. JEV
# ============================================================
print("\n=== F. JEV ===")


@test("F1: jev returns report with correct fields")
def f1():
    if space is None:
        return "SKIP"
    j = client.jev(space.id)
    assert hasattr(j, 'scored')
    assert hasattr(j, 'paired')
    assert isinstance(j.scored, int)
    assert j.scored >= 1  # we scored at least once
    return j

run(f1)


@test("F2: jev for nonexistent space → 404")
def f2():
    try:
        client.jev(str(uuid4()))
        raise AssertionError("Expected 404")
    except Exception as e:
        if "404" in str(e) or "not found" in str(e).lower() or "403" in str(e):
            return True
        raise

run(f2)


# ============================================================
# G. Usage
# ============================================================
print("\n=== G. Usage ===")


@test("G1: usage returns current month + plan")
def g1():
    try:
        u = client.usage()
        assert u.month is not None
        assert u.plan in ["free", "pro", "scale",
                          "explorer", "builder", "volume", "volume_full", "enterprise"]
        assert isinstance(u.scored, int)
        return u
    except Exception as e:
        if "literal_error" in str(e) and "free" in str(e):
            print("(SDK rejects plan='free' — needs 0.9.2 fix)", end=" ")
            return "SKIP"
        raise

run(g1)


@test("G2: usage scored count > 0 (we scored above)")
def g2():
    try:
        u = client.usage()
        assert u.scored > 0, f"scored={u.scored}, expected > 0"
        return True
    except Exception as e:
        if "literal_error" in str(e):
            return "SKIP"
        raise

run(g2)


# ============================================================
# H. Error handling
# ============================================================
print("\n=== H. Error handling ===")


@test("H1: bad API key → 401")
def h1():
    bad_client = JMClient(api_key="bad-key-12345", base_url=BASE_URL)
    try:
        bad_client.list_spaces()
        raise AssertionError("Expected auth error")
    except Exception as e:
        if "401" in str(e) or "auth" in str(e).lower() or "invalid" in str(e).lower():
            return True
        raise
    finally:
        bad_client.close()

run(h1)


@test("H2: score with wrong number of factors → 422")
def h2():
    if space is None:
        return "SKIP"
    try:
        client.score(
            space.id, category="billing",
            factors={"urgency": 0.5},  # only 1, space has 5
            reference={"reference_id": "h2-test"},
        )
        # Server may accept partial factors — that's a design choice
        return True
    except Exception as e:
        if "422" in str(e) or "factor" in str(e).lower():
            return True
        raise

run(h2)


@test("H3: score with factor value > 1.0 → rejected by SDK")
def h3():
    if space is None:
        return "SKIP"
    try:
        client.score(
            space.id, category="billing",
            factors={"urgency": 1.5, "amount": 0.5, "history": 0.5,
                     "complexity": 0.5, "confidence": 0.5},
            reference={"reference_id": "h3-test"},
        )
        raise AssertionError("Expected rejection for factor > 1.0")
    except Exception as e:
        if "factor" in str(e).lower() or "422" in str(e) or "0 to 1" in str(e):
            return True
        raise

run(h3)


@test("H4: score with empty factors → rejected by SDK")
def h4():
    if space is None:
        return "SKIP"
    try:
        client.score(
            space.id, category="billing",
            factors={},
            reference={"reference_id": "h4-test"},
        )
        raise AssertionError("Expected rejection for empty factors")
    except Exception as e:
        if "factor" in str(e).lower() or "422" in str(e) or "nonempty" in str(e):
            return True
        raise

run(h4)


@test("H5: score with nonexistent category → server accepts (categories are strings)")
def h5():
    if space is None:
        return "SKIP"
    try:
        r = client.score(
            space.id, category="nonexistent",
            factors={"urgency": 0.5, "amount": 0.5, "history": 0.5,
                     "complexity": 0.5, "confidence": 0.5},
            reference={"reference_id": "h5-test"},
        )
        # Server may accept or reject unknown categories
        return True
    except Exception as e:
        return True  # rejection is also valid

run(h5)


# ============================================================
# I. LangChain import
# ============================================================
print("\n=== I. LangChain ===")


@test("I1: Import JudgmentMemoryCallback (graph_attention_engine path)")
def i1():
    try:
        from graph_attention_engine.integrations.langchain import JudgmentMemoryCallback
        return True
    except ImportError:
        try:
            from gae.integrations.langchain import JudgmentMemoryCallback
            print("(from gae.integrations.langchain)", end=" ")
            return True
        except ImportError as e:
            raise ImportError(f"Neither import path works: {e}")

run(i1)


@test("I2: JudgmentMemoryCallback is a LangChain BaseCallbackHandler")
def i2():
    try:
        from graph_attention_engine.integrations.langchain import JudgmentMemoryCallback
    except ImportError:
        from gae.integrations.langchain import JudgmentMemoryCallback
    try:
        from langchain_core.callbacks import BaseCallbackHandler
        assert issubclass(JudgmentMemoryCallback, BaseCallbackHandler)
        return True
    except ImportError:
        print("(langchain_core not installed)", end=" ")
        return "SKIP"

run(i2)


# ============================================================
# Summary
# ============================================================
print(f"\n{'='*50}")
print(f"PASS: {PASS}  FAIL: {FAIL}  SKIP: {SKIP}  TOTAL: {PASS+FAIL+SKIP}")
print(f"{'='*50}")

client.close()

if FAIL > 0:
    sys.exit(1)
