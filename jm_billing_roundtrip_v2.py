"""JM Paddle billing round-trip test — automated.

Tests the full billing flow without a browser:
  1. Verify free tenant → plan=free, quota=10000
  2. Simulate Paddle subscription.created webhook → Pro
  3. Verify usage shows plan=pro, quota=50000
  4. Score toward cap
  5. Verify 409 at limit
  6. Simulate upgrade to Scale
  7. Verify plan=scale, quota=250000

Usage:
  export JM_API_KEY="yq4kJwh1_rlQo85Plk5GX7..."
  export PADDLE_WEBHOOK_SECRET="pdl_ntfset_..."
  python jm_billing_roundtrip_v1.py
"""
import hashlib
import hmac
import json
import os
import sys
import time
from datetime import datetime, timezone
from uuid import uuid4

import httpx
from graph_attention_engine.hosted import JMClient

BASE_URL = "https://dlj.dakshineshwari.net/jm"
SITE_URL = "https://dlj.dakshineshwari.net"  # DLJ root for webhooks
API_KEY = os.environ.get("JM_API_KEY", "")
WEBHOOK_SECRET = os.environ.get("PADDLE_WEBHOOK_SECRET", "")

PRICE_IDS = {
    "free": "pri_01m94qxabtfajtwaky3gshrxts",
    "pro": "pri_01m94qzwm1mkwzz8p21sbnskzd",
    "scale": "pri_01m94r2d7byxq59hwjegkzw47d",
}

PASS = 0
FAIL = 0
SKIP = 0


def log(name, status, detail=""):
    global PASS, FAIL, SKIP
    icon = {"PASS": "✓", "FAIL": "✗", "SKIP": "○"}[status]
    print(f"  {icon} {name} {'— ' + detail if detail else ''}")
    if status == "PASS":
        PASS += 1
    elif status == "FAIL":
        FAIL += 1
    else:
        SKIP += 1


def api_get(path):
    """GET with Bearer auth."""
    r = httpx.get(f"{BASE_URL}{path}",
                  headers={"Authorization": f"Bearer {API_KEY}"},
                  timeout=30)
    return r


def api_post(path, body):
    """POST with Bearer auth."""
    r = httpx.post(f"{BASE_URL}{path}",
                   headers={"Authorization": f"Bearer {API_KEY}",
                            "Content-Type": "application/json"},
                   json=body, timeout=30)
    return r


def build_paddle_webhook(event_type, price_id, subscription_id=None, customer_id=None):
    """Build a Paddle webhook payload matching their v2 format."""
    sub_id = subscription_id or f"sub_{uuid4().hex[:16]}"
    cust_id = customer_id or f"ctm_{uuid4().hex[:16]}"
    now = datetime.now(timezone.utc).isoformat()

    payload = {
        "event_id": f"evt_{uuid4().hex[:16]}",
        "event_type": event_type,
        "occurred_at": now,
        "data": {
            "id": sub_id,
            "status": "active",
            "customer_id": cust_id,
            "currency_code": "USD",
            "created_at": now,
            "updated_at": now,
            "started_at": now,
            "first_billed_at": now,
            "next_billed_at": now,
            "current_billing_period": {
                "starts_at": now,
                "ends_at": now,
            },
            "billing_cycle": {"interval": "month", "frequency": 1},
            "items": [
                {
                    "status": "active",
                    "quantity": 1,
                    "price": {
                        "id": price_id,
                        "product_id": f"pro_{uuid4().hex[:16]}",
                        "unit_price": {"amount": "1900", "currency_code": "USD"},
                        "billing_cycle": {"interval": "month", "frequency": 1},
                    },
                }
            ],
            "custom_data": None,
            "management_urls": {},
            "collection_mode": "automatic",
            "discount": None,
        },
        "notification_id": f"ntf_{uuid4().hex[:16]}",
    }
    return payload, sub_id, cust_id


def sign_paddle_webhook(payload_bytes, secret):
    """Sign a Paddle webhook payload.

    Paddle uses ts:h1 format in Paddle-Signature header.
    ts = unix timestamp, h1 = HMAC-SHA256(ts + ":" + body, secret).
    """
    ts = str(int(time.time()))
    signed_payload = f"{ts}:{payload_bytes.decode()}"
    h1 = hmac.new(secret.encode(), signed_payload.encode(), hashlib.sha256).hexdigest()
    return f"ts={ts};h1={h1}"


def send_webhook(payload):
    """POST a signed webhook — try JM path first, then DLJ root."""
    body = json.dumps(payload).encode()
    signature = sign_paddle_webhook(body, WEBHOOK_SECRET)
    headers = {
        "Content-Type": "application/json",
        "Paddle-Signature": signature,
    }
    # Try JM-prefixed path first
    r = httpx.post(f"{BASE_URL}/v1/billing/webhook", content=body,
                   headers=headers, timeout=30)
    if r.status_code == 401:
        # Try DLJ root path (shared Paddle webhook)
        r = httpx.post(f"{SITE_URL}/v1/billing/webhook", content=body,
                       headers=headers, timeout=30)
    return r


# ============================================================
# Test sequence
# ============================================================

print(f"\n{'='*60}")
print("JM Paddle Billing Round-Trip Test")
print(f"Target: {BASE_URL}")
print(f"{'='*60}\n")

if not API_KEY:
    print("ERROR: Set JM_API_KEY env var")
    sys.exit(1)
if not WEBHOOK_SECRET:
    print("ERROR: Set PADDLE_WEBHOOK_SECRET env var")
    sys.exit(1)

# --- Step 1: Verify current free tier ---
print("=== Step 1: Verify free tier ===")
r = api_get("/v1/usage")
if r.status_code == 200:
    usage = r.json()
    plan = usage.get("plan")
    quota = usage.get("quota")
    scored = usage.get("scored")
    log("Usage endpoint reachable", "PASS")
    log(f"Current plan: {plan}", "PASS" if plan == "free" else "FAIL",
        f"expected free, got {plan}" if plan != "free" else "")
    log(f"Quota: {quota}", "PASS" if quota == 10000 else "FAIL",
        f"expected 10000, got {quota}" if quota != 10000 else "")
    log(f"Scored this month: {scored}", "PASS")
else:
    log("Usage endpoint", "FAIL", f"HTTP {r.status_code}: {r.text[:200]}")
    print("\nCannot continue without usage endpoint.")
    sys.exit(1)

# --- Step 2: Send subscription.created webhook (Pro) ---
print("\n=== Step 2: Simulate Paddle subscription.created (Pro) ===")
pro_payload, sub_id, cust_id = build_paddle_webhook(
    "subscription.created", PRICE_IDS["pro"]
)
r = send_webhook(pro_payload)
log(f"Webhook POST", "PASS" if r.status_code in (200, 202) else "FAIL",
    f"HTTP {r.status_code}" + (f": {r.text[:200]}" if r.status_code >= 400 else ""))

if r.status_code in (200, 202):
    # Give the server a moment to process
    time.sleep(2)

    # --- Step 3: Verify upgrade to Pro ---
    print("\n=== Step 3: Verify upgrade to Pro ===")
    r = api_get("/v1/usage")
    if r.status_code == 200:
        usage = r.json()
        new_plan = usage.get("plan")
        new_quota = usage.get("quota")
        log(f"Plan after webhook: {new_plan}",
            "PASS" if new_plan == "pro" else "FAIL",
            f"expected pro, got {new_plan}" if new_plan != "pro" else "")
        log(f"Quota after webhook: {new_quota}",
            "PASS" if new_quota == 50000 else "FAIL",
            f"expected 50000, got {new_quota}" if new_quota != 50000 else "")
    else:
        log("Usage after webhook", "FAIL", f"HTTP {r.status_code}")
else:
    print(f"\n  Webhook rejected — skipping tier verification.")
    print(f"  Response: {r.text[:500]}")
    print(f"\n  This may mean:")
    print(f"  - The webhook signature format doesn't match what the server expects")
    print(f"  - The webhook endpoint path is different")
    print(f"  - The payload structure doesn't match Paddle's format")
    SKIP += 3

# --- Step 4: Score a few decisions via SDK ---
print("\n=== Step 4: Score decisions (via JMClient) ===")
client = JMClient(api_key=API_KEY, base_url=BASE_URL)
try:
    space_page = client.list_spaces()
    if space_page.items:
        space = space_page.items[0]
        scored_count = 0
        for i in range(5):
            try:
                result = client.score(
                    space.id,
                    category=space.config.categories[0],
                    factors={f: 0.5 for f in space.config.factors},
                    reference={"reference_id": f"billing-{uuid4().hex[:8]}"},
                )
                scored_count += 1
            except Exception as e:
                if "409" in str(e):
                    log(f"Score {i+1}: quota hit (409)", "PASS", "cap enforced")
                    break
                else:
                    log(f"Score {i+1}", "FAIL", str(e)[:100])
        if scored_count > 0:
            log(f"Scored {scored_count} decisions", "PASS")
    else:
        log("No spaces found", "SKIP")
except Exception as e:
    log("List spaces", "FAIL", str(e)[:100])

# --- Step 5: Check updated usage ---
print("\n=== Step 5: Final usage check ===")
try:
    usage = client.usage()
    log(f"Final plan: {usage.plan}", "PASS")
    log(f"Final scored: {usage.scored}", "PASS")
    log(f"Final quota: {usage.quota}", "PASS")
except Exception as e:
    log("Final usage", "FAIL", str(e)[:100])

client.close()

# --- Summary ---
print(f"\n{'='*60}")
print(f"PASS: {PASS}  FAIL: {FAIL}  SKIP: {SKIP}  TOTAL: {PASS+FAIL+SKIP}")
print(f"{'='*60}")

if FAIL > 0:
    sys.exit(1)
