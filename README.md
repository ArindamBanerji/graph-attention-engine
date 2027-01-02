# Graph Attention Engine (GAE)

Graph Attention Engine is a standalone, NumPy-only scoring engine that implements Cross-Graph Attention for domain-independent decision systems. It is pure Python and requires no database, network access, or event loop. GAE is licensed under Apache 2.0.

## Install

Install the published package:

```bash
pip install graph-attention-engine
```

To use the jm-service hosted client, install the optional extra:

```bash
pip install "graph-attention-engine[hosted]"
```

```python
from graph_attention_engine.hosted import JMClient

with JMClient(api_key="your-key") as client:
    spaces = client.list_spaces()
```

For editable development installs:

```bash
pip install -e ".[dev]"
```

## Quick Start

### Scaled dot-product attention

```python
import numpy as np
from gae import scaled_dot_product_attention

rng = np.random.default_rng(7)
Q = rng.normal(size=(4, 8))
K = rng.normal(size=(6, 8))
V = rng.normal(size=(6, 16))

out, weights = scaled_dot_product_attention(Q, K, V)

assert out.shape == (4, 16)
assert weights.shape == (4, 6)
```

### Profile scoring

`ProfileScorer` compares a factor vector with category-specific action centroids. The convenience factory accepts named categories and actions:

```python
import numpy as np
from gae import ProfileScorer, build_profile_scorer

categories = ["routine", "critical"]
actions = ["accept", "review", "escalate"]

# Shape: (2 categories, 3 actions, 4 factors)
mu = np.array(
    [
        [
            [0.2, 0.2, 0.1, 0.2],
            [0.5, 0.4, 0.5, 0.4],
            [0.8, 0.8, 0.9, 0.8],
        ],
        [
            [0.1, 0.2, 0.2, 0.1],
            [0.5, 0.6, 0.5, 0.6],
            [0.9, 0.9, 0.8, 0.9],
        ],
    ],
    dtype=np.float64,
)

centroids = {
    category: {
        action: mu[category_index, action_index].tolist()
        for action_index, action in enumerate(actions)
    }
    for category_index, category in enumerate(categories)
}

scorer: ProfileScorer = build_profile_scorer(
    categories=categories,
    actions=actions,
    centroids=centroids,
    n_factors=4,
)
result = scorer.score(np.array([0.85, 0.90, 0.80, 0.90]), category_index=1)

print(result.action_index)
print(result.confidence)
print(result.probabilities)
```

The returned `ScoringResult` contains the recommended `action_index`, `action_name`, calibrated `confidence`, full `probabilities`, distances, entropy, and confidence gap.

## Core API

### Core Scoring

| API | Description |
|---|---|
| `ProfileScorer` | Scores factor vectors against category and action centroids. |
| `ScoringResult` | Contains the recommendation, confidence, probabilities, and diagnostics. |
| `KernelType` | Selects the distance kernel used for scoring. |
| `build_profile_scorer` | Builds a scorer from named categories, actions, and centroid mappings. |

### Oracle

| API | Description |
|---|---|
| `OracleProvider` | Protocol for producing independent ground-truth outcomes. |
| `GTAlignedOracle` | Returns outcomes aligned with supplied ground truth. |
| `BernoulliOracle` | Samples deterministic-seeded Bernoulli outcomes. |

### Evaluation

| API | Description |
|---|---|
| `EvaluationScenario` | Defines one scored evaluation case and expected action. |
| `compute_ece` | Computes expected calibration error. |
| `run_evaluation` | Evaluates a scorer across a scenario collection. |

### Judgment

| API | Description |
|---|---|
| `compute_judgment` | Converts a scoring result into an explained judgment. |
| `CONFIDENCE_HIGH` | Threshold for high-confidence judgments. |
| `CONFIDENCE_MEDIUM` | Threshold for medium-confidence judgments. |

### Calibration

| API | Description |
|---|---|
| `CalibrationProfile` | Holds scoring and learning calibration parameters. |
| `compute_theta_min` | Computes the deployment-aware conservation threshold. |

### Primitives

| API | Description |
|---|---|
| `scaled_dot_product_attention` | Computes scaled dot-product attention and its weights. |
| `softmax` | Computes a numerically stable probability distribution. |

### Learning

| API | Description |
|---|---|
| `LearningState` | Tracks centroids and learning metadata. |
| `WeightUpdate` | Describes a validated learning update. |

### Convergence

| API | Description |
|---|---|
| `get_convergence_metrics` | Reports centroid movement and convergence diagnostics. |

### Kernels

| API | Description |
|---|---|
| `L2Kernel` | Computes standard squared Euclidean distance. |
| `DiagonalKernel` | Applies per-factor diagonal weights. |
| `CovarianceEstimator` | Estimates covariance for adaptive distance calculations. |
| `KernelSelector` | Recommends a kernel from observed data properties. |

### Persistence

| API | Description |
|---|---|
| `save_state` | Saves learning state to JSON. |
| `load_state` | Loads learning state from JSON. |

The complete public export list is available in [`gae/__init__.py`](gae/__init__.py).

## Conservation Law

GAE checks the constraint `alpha * q * V >= theta_min`, combining category coverage (`alpha`), observed quality (`q`), and verified volume (`V`). Meeting the threshold provides the operational guarantee that evidence is sufficient to maintain accuracy above the configured boundary; use [`compute_theta_min`](#calibration) to derive the deployment-aware threshold.

## Judgment Evals — Hosted Evaluation Platform

Don't want to run the engine yourself? Judgment Evals is a hosted platform built on this engine that adds learning to your AI eval pipeline.

- Free tier: 10,000 decisions/month
- Under 15ms P95, ~$0.00002/decision
- Works alongside LangSmith, Ragas, and any eval framework
- Conservation gates per category — automation earns authority from verified outcomes

```bash
pip install "graph-attention-engine[hosted]"
```

Quickstart video: https://youtu.be/HGqdlgyQ0Xc
Product page: https://rgi.dakshineshwari.net/judgment-evals/

## MCP Server

Graph Attention Engine includes a built-in [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server that exposes decision scoring as MCP tools. Any MCP-compatible client (Claude Desktop, Cursor, etc.) can connect and use GAE's cross-graph attention scoring directly.

### Install

```bash
pip install "graph-attention-engine[mcp]"
```

### Usage

```bash
# stdio transport (for Claude Desktop, Cursor)
rgi-mcp-server --categories alert_triage,incident_response --actions investigate,escalate --factors severity,confidence,blast_radius

# HTTP transport (for remote/hosted deployments)
rgi-mcp-server --http --port 8080 --categories alert_triage,incident_response --actions investigate,escalate --factors severity,confidence,blast_radius
```

### Docker

```bash
docker build -f Dockerfile.mcp -t gae-mcp .
docker run -p 8080:8080 gae-mcp
```

### MCP Tools

| Tool | Description |
|---|---|
| `score_decision` | Score a decision using cross-graph attention and compounding intelligence |
| `get_trajectory` | Retrieve the learning trajectory showing how decisions compound over time |
| `get_conservation_status` | Check conservation law compliance and scoring integrity |

### Claude Desktop Configuration

Add to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "graph-attention-engine": {
      "command": "rgi-mcp-server",
      "args": ["--categories", "alert_triage,incident_response", "--actions", "investigate,escalate", "--factors", "severity,confidence,blast_radius"]
    }
  }
}
```

## Testing

```bash
pytest tests/ -v
```

The current suite contains 1,492 passing tests.

## Documentation

- [Authoritative design document](docs/design/gae_design_v10_8.md)
- [Cross-Graph Attention mathematical foundation](https://www.dakshineshwari.net/post/cross-graph-attention-mathematical-foundation-with-experimental-validation)
- [Dakshineshwari](https://www.dakshineshwari.net)
- [Judgment Evals platform](https://rgi.dakshineshwari.net/judgment-evals/)
- [Judgment Evals quickstart tutorial](https://youtu.be/HGqdlgyQ0Xc)
- [RGI product site](https://rgi.dakshineshwari.net)

## Judgment Evals with Ragas

Install `pip install "graph-attention-engine[ragas]>=0.11.3"`, export `JM_API_KEY`, and set
`JM_BASE_URL` to your hosted endpoint. Create a space named `rag-demo` with
category `accuracy`, factor `exact_match`, and actions `pass` and `review`.
ExactMatch runs locally without model credentials. From a source checkout, install with
`python -m pip install -e ".[ragas]"`. See the [Ragas quickstart](docs/ragas-quickstart.md)
for verification, resume and run comparison.

```python
from gae.integrations.ragas_eval import RagasJEAdapter
from ragas import EvaluationDataset
from ragas.metrics import ExactMatch
with RagasJEAdapter(space_name="rag-demo", category="accuracy", factor_map={"exact_match": "exact_match"}) as adapter:
    report = adapter.evaluate(EvaluationDataset.from_list([{"response": "Paris", "reference": "Paris"}]), metrics=[ExactMatch()], run_id="demo-01", dataset_revision="cities-v1", entity_ids=["city-1"], checkpoint="demo-01.json")
```

`report.native_result` holds this call's native result (the retried subset on
resume, or None when all work was saved). Receipts and failures retain input order.
Repeat the call with the same checkpoint to resume. Use stable opaque IDs,
a new revision when data changes, and a new run ID/path for a fresh evaluation.
Pass a versioned `config_id` for your rubric, provider, model and metric parameters.
Give each concurrent native evaluation its own initialized metric instances.
The checkpoint stores identifiers, metrics, prepared requests and receipts on local disk.
Reconcile ambiguous old writes with the hosted ledger before resuming beyond your
deployment's idempotency retention window.

For precomputed experiments call `adapter.ingest(scores, **run_options)`.
For Ragas callbacks pass `adapter.as_callback(**run_options)` in a fresh callback
list, then call the collector's `finish()` after evaluation. Check
`report.failures` and `report.progress` for incomplete rows. For human review call
`adapter.verify(receipt_id, executed_action=..., evidence_id=..., observed_at=...,
factors=..., checkpoint=...)` with the saved factors and a timezone-aware time.
Reuse the original evidence ID and timestamp on retry. Trusted label automation
requires both `ground_truth_fn(entity_id)` and `auto_verify=True`.
`adapter.jev_summary()` returns the space-wide signed delta.

## License

Apache 2.0. See the [LICENSE](LICENSE) file.
