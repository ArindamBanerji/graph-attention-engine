"""JM API verification script — tests the actual SDK signatures against a live endpoint.

Run from a venv with graph-attention-engine[hosted] installed:
    pip install "graph-attention-engine[hosted]"
    export JM_API_KEY="jm_your_key_here"
    python jm_api_verify.py

Each test prints PASS/FAIL. This script reflects what the landing page
quickstart SHOULD show — if it passes, the snippets are correct.
"""
import os
import sys
from datetime import datetime, timezone

# --- Test 1: Import ---
print("Test 1: Import JMClient ...", end=" ")
try:
    from graph_attention_engine.hosted import JMClient
    print("PASS")
except ImportError as e:
    print(f"FAIL — {e}")
    sys.exit(1)

# --- Test 2: Import models ---
print("Test 2: Import Reference model ...", end=" ")
try:
    from graph_attention_engine.hosted.models import Reference
    print("PASS")
except ImportError as e:
    print(f"FAIL — {e}")
    sys.exit(1)

# --- Test 3: Instantiate client ---
print("Test 3: Create JMClient from env ...", end=" ")
try:
    client = JMClient(
        api_key=os.environ.get("JM_API_KEY"),
        base_url="https://dlj.dakshineshwari.net/jm",
    )
    print("PASS")
except Exception as e:
    print(f"FAIL — {e}")
    sys.exit(1)

# --- Test 4: create_space with string lists ---
print("Test 4: create_space(categories=list[str], actions=list[str], factors=list[str]) ...", end=" ")
try:
    space = client.create_space(
        name="quickstart-test",
        categories=["billing", "shipping", "returns"],
        actions=["auto-resolve", "escalate-L1", "escalate-L2"],
        factors=["urgency", "amount", "history", "complexity", "confidence"],
    )
    print(f"PASS — space.id={space.id}")
except Exception as e:
    print(f"FAIL — {e}")
    # Try to find existing space
    try:
        spaces = client.list_spaces()
        if spaces.items:
            space = spaces.items[0]
            print(f"  (using existing space {space.id})")
        else:
            print("  No spaces found, cannot continue")
            sys.exit(1)
    except Exception as e2:
        print(f"  list_spaces also failed: {e2}")
        sys.exit(1)

# --- Test 5: score with string category, dict factors, Reference ---
print("Test 5: score(category=str, factors=dict[str,float], reference=Reference) ...", end=" ")
try:
    result = client.score(
        space.id,
        category="billing",
        factors={
            "urgency": 0.8,
            "amount": 0.3,
            "history": 0.9,
            "complexity": 0.1,
            "confidence": 0.5,
        },
        reference={"reference_id": "inv-12345"},
    )
    print(f"PASS — action={result.action}, receipt_id={result.receipt_id}")
except Exception as e:
    print(f"FAIL — {e}")
    sys.exit(1)

# --- Test 6: verify with receipt_id, evidence_id, observed_at, executed_action ---
print("Test 6: verify(receipt_id, evidence_id, observed_at, executed_action) ...", end=" ")
try:
    verification = client.verify(
        space.id,
        receipt_id=result.receipt_id,
        evidence_id="ev-001",
        observed_at=datetime.now(timezone.utc),
        executed_action="auto-resolve",
    )
    print(f"PASS — verdict={verification.verdict}, learned={verification.learned}")
except Exception as e:
    print(f"FAIL — {e}")

# --- Test 7: gate (no category arg — returns all categories) ---
print("Test 7: gate(space_id) → GateView with categories list ...", end=" ")
try:
    gate_view = client.gate(space.id)
    for g in gate_view.categories:
        print(f"\n  {g.category}: status={g.status}, verified={g.verified}", end="")
    print(" PASS")
except Exception as e:
    print(f"FAIL — {e}")

# --- Test 8: jev ---
print("Test 8: jev(space_id) → Jev report ...", end=" ")
try:
    jev = client.jev(space.id)
    print(f"PASS — scored={jev.scored}, paired={jev.paired}, delta={jev.delta}")
except Exception as e:
    print(f"FAIL — {e}")

# --- Test 9: usage ---
print("Test 9: usage() → Usage ...", end=" ")
try:
    usage = client.usage()
    print(f"PASS — plan={usage.plan}, scored={usage.scored}, month={usage.month}")
except Exception as e:
    print(f"FAIL — {e}")

# --- Test 10: LangChain import ---
print("Test 10: Import JudgmentMemoryCallback ...", end=" ")
try:
    from graph_attention_engine.integrations.langchain import JudgmentMemoryCallback
    print("PASS")
except ImportError:
    try:
        from gae.integrations.langchain import JudgmentMemoryCallback
        print("PASS (from gae.integrations.langchain)")
    except ImportError as e:
        print(f"FAIL — {e}")

print("\n--- Done ---")
client.close()
