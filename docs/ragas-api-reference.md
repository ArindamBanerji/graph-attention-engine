# Ragas adapter API reference

Import the adapter from `gae.integrations.ragas_eval` or the lazy package
re-export `gae.integrations.RagasJEAdapter`.

The shipped integration targets Ragas 0.4.4. Ragas itself is imported lazily,
so importing GAE remains valid without the optional extra.

## `RagasJEAdapter`

```python
class RagasJEAdapter:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        space_id: str | UUID | None = None,
        space_name: str | None = None,
        category: str | None = None,
        factor_map: Mapping[str, str] | None = None,
        ground_truth_fn: Callable[[str], str | None] | None = None,
        auto_verify: bool = False,
        base_url: str | None = None,
    ) -> None: ...
```

`api_key` is optional when `JM_API_KEY` is set. `base_url` is optional when
`JM_BASE_URL` is set. Supply exactly one of `space_id` and `space_name`.
`space_name` is resolved across paginated spaces and must identify exactly one
space. `category` selects one configured category. `factor_map` maps emitted
Ragas metric names to the configured factor names. `ground_truth_fn` is called
with an entity ID only when `auto_verify=True`; return a configured action or
`None` to leave the row unverified. The adapter owns one `JMClient` with two
transport retries and closes it if construction fails.

### Context manager

```python
def __enter__(self) -> RagasJEAdapter: ...
def __exit__(self, *exc: object) -> None: ...
```

Use `with RagasJEAdapter(...) as adapter:`. `__exit__` calls `close()`.

### `close`

```python
def close(self) -> None: ...
```

Closes the owned hosted HTTP client. It is idempotent. Calls after close raise
`RuntimeError`.

### `evaluate`

```python
def evaluate(
    self,
    dataset: Any,
    *,
    metrics: Sequence[Any],
    run_id: str,
    dataset_revision: str,
    entity_ids: Sequence[str],
    checkpoint: str | Path,
    experiment_id: str | None = None,
    replicate_id: str | None = None,
    framework_version: str = "0.4.4",
    config_id: str = "default",
    **options: Any,
) -> EvalReport: ...
```

Accepted `dataset` values are a single-turn Ragas `EvaluationDataset` or a
Hugging Face `datasets.Dataset` that can be converted to one. `metrics` must
be initialized legacy single-turn Ragas metrics. `entity_ids` must be
nonblank, unique and in dataset order. `run_id`, `dataset_revision`,
`checkpoint` and the metric signature become part of the immutable checkpoint
identity.

`experiment_id` groups related runs. `replicate_id` distinguishes repeated
trials. `framework_version` records the scorer version, and `config_id`
distinguishes evaluator configurations with the same metrics. Keep these
values stable when resuming a checkpoint. The hosted run identifier in the
receipt tags is opaque. Use that identifier for run detail and comparison.

Supported native options passed by keyword are:

| Option | Meaning |
| --- | --- |
| `llm` | Ragas LLM provider |
| `embeddings` | Ragas embedding provider |
| `callbacks` | Ragas/LangChain callback handlers |
| `experiment_name` | Native Ragas experiment name |
| `run_config` | Native Ragas run configuration |
| `token_usage_parser` | Native token usage parser |
| `raise_exceptions` | Native row-error behavior |
| `column_map` | HF dataset column mapping |
| `show_progress` | Native progress display |
| `batch_size` | Native batch size |
| `allow_nest_asyncio` | Sync-only nested-loop option |
| `return_executor` | Must be explicitly false or omitted |

Other native options are rejected. `return_executor=True` is always rejected.
The native result's `scores` list must have exactly one metric dictionary per
pending native row before this call issues any JM scores. The adapter persists
a deterministic UUID idempotency key and reuses the prepared request on retry.

### `aevaluate`

```python
async def aevaluate(
    self,
    dataset: Any,
    *,
    metrics: Sequence[Any],
    run_id: str,
    dataset_revision: str,
    entity_ids: Sequence[str],
    checkpoint: str | Path,
    experiment_id: str | None = None,
    replicate_id: str | None = None,
    framework_version: str = "0.4.4",
    config_id: str = "default",
    **options: Any,
) -> EvalReport: ...
```

This has the same inputs and options except `allow_nest_asyncio` is not a
supported async option. It awaits Ragas' `aevaluate`, runs blocking JM work in
worker threads and drains an in-flight checkpoint commit before propagating
cancellation.

### `resume`

```python
def resume(
    self,
    checkpoint: str | Path,
    *,
    dataset: Any,
    metrics: Sequence[Any],
    **options: Any,
) -> EvalReport: ...
```

Reads the checkpoint identity and calls `evaluate` with its run ID, entity IDs,
revision, framework version, replicate ID and config ID. The supplied dataset,
metrics and options must still agree with the saved identity. Saved successes
are skipped, uncertain writes reuse their saved payload and key, and a
completed run issues zero new scores.

### `ingest`

```python
def ingest(
    self,
    scores: Sequence[Mapping[str, Any]],
    *,
    entity_ids: Sequence[str],
    run_id: str,
    dataset_revision: str,
    checkpoint: str | Path,
    **context: Any,
) -> EvalReport: ...
```

Ingests ordered, precomputed metric dictionaries without importing or running
Ragas. It is the bridge for `@experiment` and existing pipelines. The score
list must have exactly the same cardinality and order as `entity_ids`.
`context` may include `experiment_id`, `replicate_id`,
`framework_version`, `config_id` and a custom `framework` value for
provenance.

### `verify`

```python
def verify(
    self,
    receipt_id: UUID | str,
    *,
    executed_action: str,
    evidence_id: str,
    observed_at: datetime,
    factors: Mapping[str, float],
    checkpoint: str | Path | None = None,
) -> Verification: ...
```

Verifies a scored receipt. `executed_action` must be configured,
`evidence_id` must be nonblank, `observed_at` must be timezone-aware and
`factors` must equal the original normalized vector in the checkpoint. If
`checkpoint` is omitted, the adapter uses the path remembered for the receipt
during this process. Verification intent is written before the hosted call, so
a retry reuses the same evidence and observed time. A successful call returns
the native hosted `Verification` model.

### `as_callback`

```python
def as_callback(self, **context: Any) -> Any: ...
```

Creates a lazy LangChain `BaseCallbackHandler`. Required context keys are
`run_id`, `dataset_revision`, `entity_ids` and `checkpoint`. A row chain
must start with metadata `{"type": "row", "row_index": integer}`. Row UUIDs
are correlated with `on_chain_end`; nested metric/LLM spans and duplicate
ends are ignored. The returned collector exposes:

```python
def finish(self) -> EvalReport: ...
def drain(self) -> EvalReport: ...  # alias for finish
```

Both methods snapshot buffered rows in input order and use the same ingest and
checkpoint path as native evaluation. Missing row callbacks become failures.

### `jev_summary`

```python
def jev_summary(self) -> float | None: ...
```

Returns the signed `jm.jev(space_id).delta` for the entire space. It can be
positive, zero, negative or `None`.

## `EvalReport`

```python
@dataclass
class EvalReport:
    run_id: str
    experiment_id: str | None
    dataset_revision: str
    native_result: Any
    receipts: list[dict[str, Any]]
    failures: list[dict[str, Any]]
    progress: dict[str, int]
```

`native_result` is the Ragas `EvaluationResult` returned by the native runner
for the current call, or `None` when no native work was needed. `receipts`
and `failures` preserve input order. `progress` counts every row status
present in the checkpoint.

## Row result shape

The shipped module does not export a `RowResult` class or dataclass. Its
public row results are serializable dictionaries in
`EvalReport.receipts` and `EvalReport.failures`. Treat the following as the
effective `RowResult` shape, with optional fields present according to
lifecycle state.

When the last issued receipt accounts for the entire input, its reference tags
include the total rows and the number rejected during metric validation. Hosted
run history can then display a failure count. A run with no issued receipts
exists only in its checkpoint. The checkpoint also preserves transport errors,
individual reasons and any verification failures.

| Field | Type | When present |
| --- | --- | --- |
| `entity_id` | `str` | Every input row |
| `raw_metrics` | `dict[str, float \| None]` | After normalization |
| `payload.category` | `str` | Valid rows |
| `payload.factors` | `dict[str, float]` | Valid rows |
| `payload.reference.reference_id` | `str` | Valid rows |
| `payload.reference.reference_tags` | `list[str]` | Valid rows |
| `key` | `str` UUID | Prepared rows; never a secret |
| `status` | `str` | Every checkpoint row |
| `prepared_at` | `str` ISO timestamp | Prepared rows |
| `receipt_id` | `str` UUID | Issued rows |
| `action` | `str` | Issued rows |
| `tier` | `str` | Issued rows |
| `confidence` | `float` | Issued rows |
| `reason` | `str` | Failure rows |
| `retryable` | `bool` | Transport/verification failures |
| `http_status` | `int \| None` | Score request failed. Transport errors have no HTTP status. |
| `verification_intent` | `dict[str, str]` | Manual verification staged |
| `verification` | `dict[str, Any]` | Successful verification |

The checkpoint omits prompts, answers, context and API keys. Do not treat a
missing metric as a zero. Invalid rows appear in `failures` and are not
issued.
