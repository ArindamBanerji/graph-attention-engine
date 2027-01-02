# Ragas + Judgment Evals quickstart

This guide takes a Ragas evaluation from a local metric score to a verified,
learned Judgment Evals decision. It targets Ragas **0.4.4**, the release pinned
by the `graph-attention-engine[ragas]` extra.

## 1. Prerequisites

Get an owner key from [Brain](https://dlj.dakshineshwari.net/jm/brain/).
Install the optional integration and export the credentials used by the hosted
client. `JM_BASE_URL` is optional. Set it when your account uses a non-default
JM endpoint.

```bash
python -m pip install "graph-attention-engine[ragas]>=0.11.3"
export JM_API_KEY="your-api-key"
export JM_BASE_URL="https://dlj.dakshineshwari.net/jm"
```

The Ragas extra starts with GAE 0.11.3. To try the integration from a source
checkout before that release is available in your package index, run
`python -m pip install -e ".[ragas]"` in the GAE repository.

Create one JM space before running the adapter. The space axes must match the
factor vector that the adapter will issue. This example uses one category,
one factor and two actions.

```python
from graph_attention_engine.hosted import JMClient

with JMClient() as jm:
    space = jm.create_space(
        name="rag-demo",
        categories=["accuracy"],
        actions=["pass", "review"],
        factors=["exact_match"],
    )
    print(space.id)
```

Use a pre-created space for repeatable runs. The adapter resolves a name across
the paginated space list and fails if the name is missing or ambiguous.

## 2. Run the five-line evaluation

This is the smallest complete example. `ExactMatch` is deterministic and does
not require an LLM or embedding provider.

```python
from gae.integrations.ragas_eval import RagasJEAdapter
from ragas import EvaluationDataset
from ragas.metrics import ExactMatch
with RagasJEAdapter(space_name="rag-demo", category="accuracy", factor_map={"exact_match": "exact_match"}) as adapter:
    report = adapter.evaluate(EvaluationDataset.from_list([{"response": "Paris", "reference": "Paris"}]), metrics=[ExactMatch()], run_id="demo-01", dataset_revision="cities-v1", entity_ids=["city-1"], checkpoint="demo-01.json")
```

Every valid input row produces at most one JM decision. The entity ID is stable
across scorer runs, while `run_id` identifies this evaluation run.

## 3. Understand the output

`report` is an `EvalReport` with these fields:

```python
print(report.run_id)          # "demo-01"
print(report.dataset_revision)
print(report.progress)         # e.g. {"scored": 1}
print(report.receipts[0]["receipt_id"])
print(report.receipts[0]["action"])
print(report.receipts[0]["payload"]["factors"])
```

- `run_id`, `experiment_id` and `dataset_revision` identify the evaluation.
- `native_result` is the original Ragas `EvaluationResult` for work performed
  in this call. It is `None` when a completed checkpoint has no native work to
  repeat.
- `receipts` contains issued JM rows in input order. Each row retains the
  entity ID, raw metric values, normalized payload, deterministic idempotency
  key, receipt ID, action, confidence and tier.
- `failures` contains invalid metrics, native row failures, uncertain or
  terminal writes and verification failures. A failed metric is never turned
  into zero.
- `progress` counts row statuses such as `scored`, `invalid_metric`,
  `uncertain`, `terminal`, `verification_failed` and `unattempted`.

## 4. Add verification

Trusted automation can return a configured action for each entity. It must be
enabled explicitly with `auto_verify=True`. Returning `None` leaves the row
unverified.

```python
def trusted_label(entity_id: str) -> str | None:
    labels = {"city-1": "pass"}
    return labels.get(entity_id)

with RagasJEAdapter(
    space_name="rag-demo",
    category="accuracy",
    factor_map={"exact_match": "exact_match"},
    ground_truth_fn=trusted_label,
    auto_verify=True,
) as adapter:
    trusted_report = adapter.evaluate(
        EvaluationDataset.from_list([{"response": "Paris", "reference": "Paris"}]),
        metrics=[ExactMatch()],
        run_id="demo-verified",
        dataset_revision="cities-v1",
        entity_ids=["city-1"],
        checkpoint="demo-verified.json",
    )
```

To review the original `demo-01` decision, use its receipt from step 2.
Use the action the reviewer chose and the timestamp from their review record.
On retry, enter the same review timestamp, including its UTC offset.

```python
from datetime import datetime

receipt = report.receipts[0]
with RagasJEAdapter(space_name="rag-demo") as adapter:
    outcome = adapter.verify(
        receipt["receipt_id"],
        executed_action="pass",
        evidence_id="human-review-city-1",
        observed_at=datetime.fromisoformat(input("Review time (ISO 8601 with UTC offset): ")),
        factors=receipt["payload"]["factors"],
        checkpoint="demo-01.json",
    )
    print(outcome.verdict, outcome.learned, outcome.gate.status)
```

The hosted service records the verification and makes the decision eligible for
the configured learning and gate policy.

## 5. Resume an interrupted run

The checkpoint is versioned JSON written with atomic replacement. It stores the
prepared factor payload and idempotency key before a score is sent, so an
uncertain write can be retried with the exact same request.

```python
with RagasJEAdapter(space_name="rag-demo", category="accuracy", factor_map={"exact_match": "exact_match"}) as adapter:
    report = adapter.resume(
        "demo-01.json",
        dataset=EvaluationDataset.from_list([{"response": "Paris", "reference": "Paris"}]),
        metrics=[ExactMatch()],
    )
```

Resume uses the immutable run identity in the checkpoint. A changed dataset
revision, row order, entity ID, metric signature, space or configuration is
rejected. Re-running a completed checkpoint issues zero new scores. Use a new
`run_id` and checkpoint path for an intentional new evaluation.

## 6. Use an existing Ragas pipeline with `as_callback`

Ragas row chains expose `type="row"` and `row_index` metadata. The collector
matches the row chain UUID to its end event, ignores nested metric and LLM
spans, and buffers rows safely across threads.

```python
from ragas import EvaluationDataset
from ragas.metrics import ExactMatch
from ragas import evaluate

dataset = EvaluationDataset.from_list([
    {"response": "Paris", "reference": "Paris"},
    {"response": "Berlin", "reference": "Berlin"},
])
with RagasJEAdapter(space_name="rag-demo", category="accuracy", factor_map={"exact_match": "exact_match"}) as adapter:
    collector = adapter.as_callback(
        run_id="pipeline-01",
        dataset_revision="cities-v1",
        entity_ids=["city-1", "city-2"],
        checkpoint="pipeline-01.json",
    )
    evaluate(dataset, metrics=[ExactMatch()], callbacks=[collector], show_progress=False)
    pipeline_report = collector.finish()  # collector.drain() is an alias.
```

If a row chain errors, its failure is retained and other completed rows can
still issue receipts. Calling `finish()` or `drain()` is explicit and required.

## 7. Run asynchronously

`aevaluate()` awaits Ragas' native coroutine and moves blocking JM operations
to bounded worker threads. It has the same required inputs and returns the same
`EvalReport`.

```python
from ragas import EvaluationDataset
from ragas.metrics import ExactMatch
import asyncio

async def main() -> None:
    with RagasJEAdapter(space_name="rag-demo", category="accuracy", factor_map={"exact_match": "exact_match"}) as adapter:
        report = await adapter.aevaluate(
            EvaluationDataset.from_list([{"response": "Paris", "reference": "Paris"}]),
            metrics=[ExactMatch()],
            run_id="async-01",
            dataset_revision="cities-v1",
            entity_ids=["city-1"],
            checkpoint="async-01.json",
        )
        print(report.progress)

asyncio.run(main())
```

Use fresh metric instances for concurrent evaluations because Ragas temporarily
binds metric resources during execution.

## 8. Multiple metrics and mixed categories

One decision has one category and a complete configured factor vector. Multiple
metrics can feed one category when the space has all corresponding factors and
the adapter has an explicit mapping.

```python
with JMClient() as jm:  # One-time setup for this optional, two-factor space.
    quality = jm.create_space(name="rag-quality", categories=["quality"], actions=["pass", "review"],
                              factors=["faithfulness", "recall"])

with RagasJEAdapter(
    space_id=quality.id,
    category="quality",
    factor_map={
        "faithfulness": "faithfulness",
        "context_recall": "recall",
    },
) as adapter:
    # Use the ordered score dictionaries from your existing experiment.
    quality_report = adapter.ingest(
        [{"faithfulness": 0.8, "context_recall": 0.6}],
        run_id="quality-01",
        dataset_revision="answers-v3",
        entity_ids=["ragas-1"],
        checkpoint="quality-01.json",
    )
```

For metrics whose default categories differ, such as `faithfulness` (`accuracy`)
and `context_precision` (`retrieval`), either configure one space/category with
an explicit `factor_map` or run separate adapters. An adapter rejects an
incomplete vector, duplicate normalized factor or conflicting implicit category.
Mode-suffixed emitted names such as `context_recall(mode=precision)` must be
used exactly in an explicit mapping.

## 9. Compare two runs

Ragas reports its own metrics. JE's paired comparison joins two completed runs
by their stable entity IDs. Send the same space ID and two distinct run IDs to
the hosted comparison endpoint. Open Brain → Integrations → Ragas to view run history.
Paired comparison and the full receipt ledger require workspace-owner access on an eligible plan.

```python
import os
import httpx
from gae.integrations.ragas_eval import EvalReport

def hosted_run_id(local_report: EvalReport) -> str:
    tags = local_report.receipts[0]["payload"]["reference"]["reference_tags"]
    return next(tag[4:] for tag in tags if tag.startswith("run-"))

response = httpx.post(
    f"{os.environ['JM_BASE_URL']}/v1/runs/compare",
    headers={"Authorization": f"Bearer {os.environ['JM_API_KEY']}"},
    json={"space_id": str(space.id), "run_ids": [hosted_run_id(report), hosted_run_id(trusted_report)]},
    timeout=30,
)
response.raise_for_status()
comparison = response.json()
print(comparison["matched_count"], comparison["agreements"])
print(comparison["per_factor_correlation"])
```

Use the same dataset revision and entity IDs for a meaningful pairing. The
Brain comparison view adds disagreement rows, verified-action agreement and
Wilson intervals to this API summary.

## 10. FAQ

### `ImportError` says to install the Ragas extra

Install the optional dependencies in the environment that runs the evaluator:

```bash
python -m pip install "graph-attention-engine[ragas]>=0.11.3"
```

The base GAE import remains usable without Ragas. The adapter imports Ragas
only when evaluation, callback creation or another Ragas-dependent path is
used.

### Which Ragas versions are supported?

The tested and pinned release is **0.4.4**. The adapter uses the legacy
single-turn `EvaluationDataset`, initialized legacy metric objects, and the
`evaluate`/`aevaluate` result's `scores` list. The newer collections API is
not the target boundary. `return_executor=True` is rejected.

### Why did a row fail instead of receiving a zero?

Missing, NaN, infinite, non-numeric, out-of-range or duplicate metric values
are failures. Inspect `report.failures` and its `reason`. Correct the source
metric or mapping and resume with the same checkpoint only when the prepared
input is unchanged.

Older checkpoints retain their prepared reference format. If an older client
recorded a terminal HTTP 422 for a generated reference, start a new run and
checkpoint with only those affected entity IDs after updating the adapter.
Keep the original checkpoint for the receipts that already succeeded.

### Why does the adapter reject my mapping?

`factor_map` must map emitted metric names to every configured space factor
exactly once. The normalized values must be finite numbers from 0 to 1. A
single decision cannot combine implicit metrics from different categories.

### Can I call `jev_summary()` after the run?

Yes. `adapter.jev_summary()` returns the space-wide signed JEV delta. It can be
positive, zero, negative or `None`, depending on the hosted data.

### Where do I find the receipt?

Use `report.receipts` for issued rows. Each receipt has a server
`receipt_id`, the issued action, confidence and tier, plus its normalized
payload. The default checkpoint does not persist prompts, answers, raw context
or API keys.
