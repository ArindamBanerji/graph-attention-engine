"""Bridge Ragas 0.4.4 row scores to resumable Judgment Evals receipts."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import tempfile
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any
from uuid import UUID

_hosted_import_error: ModuleNotFoundError | None = None
try:
    from graph_attention_engine.hosted import JMAPIError, JMClient, JMError, Verification
except ModuleNotFoundError as exc:
    if exc.name not in {"httpx", "pydantic"}:
        raise
    _hosted_import_error = exc

Record = dict[str, Any]
DEFAULTS = {
    "faithfulness": ("faithfulness", "accuracy"),
    "answer_relevancy": ("relevancy", "accuracy"),
    "answer_correctness": ("correctness", "accuracy"),
    "answer_similarity": ("similarity", "accuracy"),
    "context_precision": ("precision", "retrieval"),
    "context_recall": ("recall", "retrieval"),
}
OPTIONS = {
    "llm",
    "embeddings",
    "callbacks",
    "experiment_name",
    "run_config",
    "token_usage_parser",
    "raise_exceptions",
    "column_map",
    "show_progress",
    "batch_size",
    "return_executor",
}
HINT = "Install graph-attention-engine[ragas] to use the Ragas integration."
DIGEST_LETTERS = str.maketrans("0123456789abcdef", "ghijklmnopqrstuv")


def _digest(*parts: Any) -> str:
    data = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _write(path: Path, data: Record) -> None:
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, allow_nan=False, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _lock(path: Path) -> Any:
    try:
        from filelock import FileLock
    except ImportError as exc:
        raise ImportError(HINT) from exc

    return FileLock(str(path) + ".lock", timeout=30)


def _read(path: Path) -> Record:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _retryable(error: JMError) -> bool:
    return not isinstance(error, JMAPIError) or error.status in {408, 429} or error.status >= 500


@dataclass
class EvalReport:
    run_id: str
    experiment_id: str | None
    dataset_revision: str
    native_result: Any
    receipts: list[Record]
    failures: list[Record]
    progress: dict[str, int]


@dataclass
class _Run:
    path: Path
    identity: Record
    pending: list[int]


@dataclass(frozen=True)
class _RowError:
    reason: str


def _native(
    dataset: Any, metrics: Sequence[Any], options: Record, asynchronous: bool
) -> tuple[Any, list[Any], Record]:
    try:
        from datasets import Dataset  # type: ignore[import]
        from ragas import EvaluationDataset, SingleTurnSample, aevaluate, evaluate  # type: ignore[import]
        from ragas.metrics.base import ModeMetric, SingleTurnMetric  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(HINT) from exc
    allowed = OPTIONS if asynchronous else OPTIONS | {"allow_nest_asyncio"}
    if options.keys() - allowed or options.get("return_executor", False) is not False:
        raise ValueError("Unsupported native option or return_executor=True")
    options = dict(options, return_executor=False)
    if isinstance(options.get("callbacks"), list):
        options["callbacks"] = list(options["callbacks"])
    if not metrics or any(not isinstance(m, SingleTurnMetric) for m in metrics):
        raise ValueError("Supply initialized legacy single-turn Ragas metrics")
    names = [f"{m.name}(mode={m.mode})" if isinstance(m, ModeMetric) else m.name for m in metrics]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate emitted metric key")
    if isinstance(dataset, EvaluationDataset):
        if not all(isinstance(row, SingleTurnSample) for row in dataset.samples):
            raise ValueError("Expected single-turn samples")
        rows = dataset.to_list()
    elif isinstance(dataset, Dataset):
        from ragas.utils import convert_v1_to_v2_dataset  # type: ignore[import]
        from ragas.validation import remap_column_names  # type: ignore[import]

        rows = dataset.to_list()
        mapped = convert_v1_to_v2_dataset(remap_column_names(dataset, options.get("column_map") or {}))
        samples = EvaluationDataset.from_list(mapped.to_list()).samples
        if not all(isinstance(row, SingleTurnSample) for row in samples):
            raise ValueError("Expected single-turn HF rows")
    else:
        raise TypeError("Supply EvaluationDataset or Hugging Face Dataset")
    return (aevaluate if asynchronous else evaluate), rows, options


def _subset(dataset: Any, indices: list[int]) -> Any:
    if len(indices) == len(dataset):
        return dataset
    if hasattr(dataset, "select"):
        return dataset.select(indices)
    return type(dataset)(samples=[dataset.samples[i] for i in indices])


class RagasJEAdapter:
    """Evaluate single-turn datasets and issue resumable receipts in one JM space."""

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
    ) -> None:
        if _hosted_import_error is not None:
            raise ImportError(HINT) from _hosted_import_error
        if (space_id is None) == (space_name is None) or (
            space_name is not None and not space_name.strip()
        ):
            raise ValueError("Provide exactly one valid space_id or space_name")
        target = UUID(str(space_id)) if space_id is not None else None
        self._lock = threading.RLock()
        self._metrics_lock = threading.Lock()
        self._closed = False
        self._busy_metrics: set[int] = set()
        self._paths: dict[str, Path] = {}
        self.category = category
        self._map = dict(factor_map or {})
        self._label = ground_truth_fn if auto_verify else None
        self.jm = JMClient(api_key=api_key, base_url=base_url, max_retries=2)
        try:
            cursor = None
            seen: set[str] = set()
            matches: list[Any] = []
            while True:
                page = self.jm.list_spaces(limit=100, cursor=cursor)
                matches.extend(
                    s for s in page.items if (s.id == target if target else s.config.name == space_name)
                )
                cursor = page.next_cursor
                if cursor is None:
                    break
                if cursor in seen:
                    raise RuntimeError("Repeated space cursor")
                seen.add(cursor)
            if len(matches) != 1:
                raise ValueError("Expected one matching JM space")
            self.space_id = matches[0].id
            config = matches[0].config
            self._axes = dict(
                factors=list(config.factors),
                actions=list(config.actions),
                categories=list(config.categories),
            )
            if category is not None and category not in config.categories:
                raise ValueError("Category is absent from space")
            if self._map and (
                set(self._map.values()) != set(config.factors) or len(self._map) != len(config.factors)
            ):
                raise ValueError("Mapping must cover the configured vector exactly once")
        except BaseException:
            self.jm.close()
            raise

    def _client(self, method: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            if self._closed:
                raise RuntimeError("Adapter is closed")
            return method(*args, **kwargs)

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self.jm.close()

    def __enter__(self) -> RagasJEAdapter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def jev_summary(self) -> float | None:
        return self._client(self.jm.jev, self.space_id).delta

    @contextmanager
    def _own_metrics(self, metrics: Sequence[Any]) -> Iterator[None]:
        ids = {id(metric) for metric in metrics}
        with self._metrics_lock:
            if ids & self._busy_metrics:
                raise ValueError("Supply fresh metric instances for concurrent evaluations")
            self._busy_metrics.update(ids)
        try:
            yield
        finally:
            with self._metrics_lock:
                self._busy_metrics.difference_update(ids)

    def _open(
        self,
        *,
        run_id: str,
        dataset_revision: str,
        entity_ids: Sequence[str],
        checkpoint: str | Path,
        source: str,
        inputs: str,
        experiment_id: str | None = None,
        replicate_id: str | None = None,
        framework_version: str = "0.4.4",
        config_id: str = "default",
        framework: str = "ragas",
        metric_signature: str = "",
    ) -> _Run:
        ids = list(entity_ids)
        if (
            isinstance(entity_ids, str)
            or not ids
            or any(
                not isinstance(v, str) or not v.strip()
                for v in [*ids, run_id, dataset_revision, framework, framework_version, config_id]
            )
            or any(v is not None and (not isinstance(v, str) or not v.strip())
                   for v in (experiment_id, replicate_id))
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Nonblank run, revision and unique stable entity IDs required")
        identity = dict(
            run_id=run_id,
            experiment_id=experiment_id,
            dataset_revision=dataset_revision,
            entity_ids=ids,
            replicate_id=replicate_id,
            framework=framework,
            framework_version=framework_version,
            config_id=config_id,
            space_id=str(self.space_id),
            category=self.category,
            factor_map=self._map,
            axes=self._axes,
            source=source,
            metric_signature=metric_signature,
            inputs=inputs,
        )
        path = Path(checkpoint).resolve()
        with _lock(path):
            if not path.exists():
                identity["reference_format"] = "letters-v1"
                _write(
                    path,
                    dict(
                        version=1,
                        identity=identity,
                        rows=[dict(entity_id=e, status="unattempted") for e in ids],
                    ),
                )
            state = _read(path)
            if state.get("identity", {}).get("reference_format") == "letters-v1":
                identity["reference_format"] = "letters-v1"
            if (
                state.get("version") != 1
                or state.get("identity") != identity
                or [r["entity_id"] for r in state["rows"]] != ids
            ):
                raise ValueError("Checkpoint run, input or configuration mismatch")
            pending = [
                i for i, r in enumerate(state["rows"]) if "payload" not in r and "receipt_id" not in r
            ]
        return _Run(path, identity, pending)

    def _prepare(self, scores: Mapping[str, Any] | _RowError, row: Record, identity: Record) -> None:
        raw: Record = {}
        row["raw_metrics"] = raw
        if isinstance(scores, _RowError):
            raise ValueError(scores.reason)
        if not isinstance(scores, Mapping):
            raise ValueError("Expected a metric dictionary")
        factors: dict[str, float] = {}
        categories = set()
        errors = []
        for name in self._map or scores:
            if not isinstance(name, str):
                raise ValueError("Expected a metric name")
            base = name.split("(mode=", 1)[0]
            if not self._map and base not in DEFAULTS:
                errors.append("unmapped metric needs an explicit factor_map")
                continue
            default_factor, default_category = DEFAULTS.get(base, (name, None))
            factor = self._map.get(name, default_factor)
            number = scores.get(name)
            if isinstance(number, bool) or not isinstance(number, Real):
                raw[name] = None
                errors.append(f"missing or nonfinite metric {name}")
                continue
            try:
                value = float(number)
            except OverflowError:
                raw[name] = None
                errors.append(f"out-of-range metric {name}")
                continue
            if not math.isfinite(value):
                raw[name] = None
                errors.append(f"nonfinite metric {name}")
                continue
            raw[name] = value
            if not 0 <= value <= 1 or factor in factors:
                errors.append(f"out-of-range or duplicate factor {name}")
                continue
            factors[factor] = value
            categories.add(self.category or default_category)
        if errors:
            raise ValueError(", ".join(errors))
        if set(factors) != set(self._axes["factors"]):
            raise ValueError("incomplete configured factor vector")
        if len(categories) != 1 or not categories <= set(self._axes["categories"]):
            raise ValueError("metrics need a common configured category")
        entity = row["entity_id"]
        letters = identity.get("reference_format") == "letters-v1"

        def digest_tag(name: str, *parts: Any) -> str:
            value = _digest(*parts)[:40]
            return name + ("-hx_" + value.translate(DIGEST_LETTERS) if letters else "-" + value)

        tags = [
            digest_tag("entity", identity["dataset_revision"], entity),
            digest_tag(
                "run",
                identity["run_id"],
                identity["framework"],
                identity["replicate_id"],
                identity["dataset_revision"],
                identity["experiment_id"],
            ),
        ]
        if identity["experiment_id"] is not None:
            tags.append(digest_tag("exp", identity["experiment_id"]))
        if identity["framework"] == "ragas":
            tags.append("framework-ragas")
        elif letters and identity["framework"] in {"custom", "langsmith", "deepeval"}:
            tags.append("framework-" + identity["framework"])
        scope = {k: v for k, v in identity.items() if k not in {"entity_ids", "inputs", "reference_format"}}
        key = str(UUID(hex=_digest(scope, entity)[:32]))
        reference_id = "ref-" + key.replace("-", "").translate(DIGEST_LETTERS) if letters else key
        row.update(
            payload=dict(
                category=categories.pop(),
                factors=factors,
                reference=dict(reference_id=reference_id, reference_tags=tags),
            ),
            key=key,
            status="prepared",
        )

    def _verify_row(
        self,
        path: Path,
        state: Record,
        row: Record,
        action: str,
        evidence: str,
        observed: datetime,
        factors: Mapping[str, float],
    ) -> Verification:
        if (
            action not in self._axes["actions"]
            or not isinstance(evidence, str)
            or not evidence.strip()
            or not isinstance(observed, datetime)
            or observed.utcoffset() is None
            or dict(factors) != row["payload"]["factors"]
        ):
            raise ValueError(
                "Verification needs a configured action, evidence ID, aware time and original factors"
            )
        intent = dict(action=action, evidence_id=evidence, observed_at=observed.isoformat())
        if row.get("verification_intent", intent) != intent:
            raise ValueError("Conflicting verification intent")
        if "verification" in row:
            return Verification.model_validate(row["verification"])
        row["verification_intent"] = intent
        _write(path, state)
        try:
            result = self._client(
                self.jm.verify,
                self.space_id,
                row["receipt_id"],
                evidence,
                observed,
                action,
                factors=factors,
            )
        except JMError as exc:
            row.update(
                status="verification_failed", reason=type(exc).__name__, retryable=_retryable(exc)
            )
            _write(path, state)
            raise
        row["verification"] = result.model_dump(mode="json")
        row["status"] = "scored"
        row.pop("reason", None)
        row.pop("retryable", None)
        _write(path, state)
        return result

    def verify(
        self,
        receipt_id: UUID | str,
        *,
        executed_action: str,
        evidence_id: str,
        observed_at: datetime,
        factors: Mapping[str, float],
        checkpoint: str | Path | None = None,
    ) -> Verification:
        rid = str(receipt_id)
        with self._lock:
            path = Path(checkpoint).resolve() if checkpoint else self._paths[rid]
        with _lock(path), self._lock:
            state = _read(path)
            if state["version"] != 1 or state["identity"]["space_id"] != str(self.space_id):
                raise ValueError("Wrong verification checkpoint")
            row = next((r for r in state["rows"] if r.get("receipt_id") == rid), None)
            if row is None:
                raise ValueError("Receipt absent from checkpoint")
            return self._verify_row(path, state, row, executed_action, evidence_id, observed_at, factors)

    def _commit(
        self,
        run: _Run,
        scores: Sequence[Mapping[str, Any] | _RowError],
        native: Any,
        stop: threading.Event | None = None,
        precomputed: Sequence[Mapping[str, Any]] | None = None,
    ) -> EvalReport:
        if len(scores) != len(run.pending):
            raise ValueError("Result cardinality differs from dataset")
        incoming = dict(zip(run.pending, scores))
        with _lock(run.path), self._lock:
            state = _read(run.path)
            if state["version"] != 1 or state["identity"] != run.identity:
                raise ValueError("Checkpoint replaced during evaluation")
            if precomputed is not None:
                for row, supplied in zip(state["rows"], precomputed):
                    if "receipt_id" in row:
                        checked = {"entity_id": row["entity_id"]}
                        self._prepare(supplied, checked, run.identity)
                        saved = row["payload"]
                        reference = saved["reference"]
                        # Outcome counts can change as other rows are repaired.
                        # All inputs that identified this issued decision must still match.
                        tags = [tag for tag in reference["reference_tags"] if not tag.startswith("result-")]
                        comparable = {**saved, "reference": {**reference, "reference_tags": tags}}
                        if checked["payload"] != comparable:
                            raise ValueError("Checkpoint scored input mismatch")
            prepared: dict[int, Record] = {}
            invalid: dict[int, str] = {}
            for index, supplied_score in incoming.items():
                row = state["rows"][index]
                if "payload" in row or "receipt_id" in row:
                    continue
                candidate = {"entity_id": row["entity_id"]}
                try:
                    self._prepare(supplied_score, candidate, run.identity)
                    prepared[index] = candidate
                except ValueError as exc:
                    invalid[index] = str(exc)
                    row["raw_metrics"] = candidate.get("raw_metrics", {})
            last_prepared = max(prepared, default=-1)
            for index, row in enumerate(state["rows"]):
                if stop and stop.is_set():
                    break
                if "receipt_id" not in row:
                    if row["status"] == "terminal":
                        continue
                    if "payload" not in row:
                        if index in invalid:
                            row.update(status="invalid_metric", reason=invalid[index], retryable=True)
                            _write(run.path, state)
                            continue
                        row.update(prepared[index])
                        if index == last_prepared and run.identity.get("reference_format") == "letters-v1":
                            total = len(state["rows"])
                            issued = sum("receipt_id" in entry for entry in state["rows"])
                            if issued + 1 + len(invalid) == total:
                                # This last request completes the accounting only if it commits.
                                row["payload"]["reference"]["reference_tags"].append(
                                    f"result-{total}_{len(invalid)}")
                        row["prepared_at"] = datetime.now(timezone.utc).isoformat()
                        _write(run.path, state)
                    payload = row["payload"]
                    try:
                        result = self._client(
                            self.jm.score,
                            self.space_id,
                            payload["category"],
                            payload["factors"],
                            payload["reference"],
                            idempotency_key=row["key"],
                        )
                    except JMError as exc:
                        status = exc.status if isinstance(exc, JMAPIError) else None
                        transient = _retryable(exc)
                        row.update(
                            status="uncertain" if transient else "terminal",
                            reason=type(exc).__name__,
                            http_status=status,
                            retryable=transient,
                        )
                        _write(run.path, state)
                        if status in {401, 403, 404, 402}:
                            break
                        continue
                    row.update(
                        receipt_id=str(result.receipt_id),
                        action=result.action,
                        tier=result.tier,
                        confidence=result.confidence,
                        status="scored",
                    )
                    row.pop("reason", None)
                    row.pop("retryable", None)
                    row.pop("http_status", None)
                    _write(run.path, state)
                if (self._label or row.get("verification_intent")) and "verification" not in row:
                    intent = row.get("verification_intent")
                    try:
                        if intent:
                            action = intent["action"]
                        elif self._label is not None:
                            try:
                                action = self._label(row["entity_id"])
                            except Exception as exc:
                                row.update(
                                    status="verification_failed",
                                    reason=type(exc).__name__,
                                    retryable=True,
                                )
                                _write(run.path, state)
                                continue
                        else:
                            continue
                        if action is not None:
                            observed = (
                                datetime.fromisoformat(intent["observed_at"])
                                if intent
                                else datetime.now(timezone.utc)
                            )
                            evidence = intent["evidence_id"] if intent else "label-" + row["payload"]["reference"]["reference_id"]
                            self._verify_row(
                                run.path,
                                state,
                                row,
                                action,
                                evidence,
                                observed,
                                row["payload"]["factors"],
                            )
                    except (JMError, ValueError) as exc:
                        row.update(
                            status="verification_failed",
                            reason=type(exc).__name__,
                            retryable=isinstance(exc, JMError) and _retryable(exc),
                        )
                        _write(run.path, state)
                        if isinstance(exc, JMAPIError) and exc.status in {401, 402, 403, 404}:
                            break
            receipts = [r for r in state["rows"] if "receipt_id" in r]
            self._paths.update({r["receipt_id"]: run.path for r in receipts})
            return EvalReport(
                run.identity["run_id"],
                run.identity["experiment_id"],
                run.identity["dataset_revision"],
                native,
                receipts,
                [r for r in state["rows"] if r["status"] not in {"scored", "unattempted"}],
                dict(Counter(r["status"] for r in state["rows"])),
            )

    def ingest(
        self,
        scores: Sequence[Mapping[str, Any]],
        *,
        entity_ids: Sequence[str],
        run_id: str,
        dataset_revision: str,
        checkpoint: str | Path,
        **context: Any,
    ) -> EvalReport:
        if len(scores) != len(entity_ids):
            raise ValueError("Result cardinality differs from entity IDs")
        run = self._open(
            run_id=run_id,
            dataset_revision=dataset_revision,
            entity_ids=entity_ids,
            checkpoint=checkpoint,
            source="ingest",
            inputs=_digest(list(entity_ids)),
            **context,
        )
        return self._commit(run, [scores[i] for i in run.pending], None, precomputed=scores)

    def _evaluation(
        self, dataset: Any, metrics: Sequence[Any], options: Record, asynchronous: bool, context: Record
    ) -> tuple[Any, Record, _Run]:
        runner, rows, kwargs = _native(dataset, metrics, options, asynchronous)
        if len(rows) != len(context["entity_ids"]):
            raise ValueError("Dataset cardinality differs from entity IDs")
        signature = [
            (type(m).__module__, type(m).__qualname__, m.name, str(getattr(m, "mode", "")))
            for m in metrics
        ]
        run = self._open(
            **context,
            source="native",
            inputs=_digest(rows),
            metric_signature=_digest(signature, kwargs.get("column_map")),
        )
        return (
            runner,
            dict(
                kwargs,
                metrics=list(metrics),
                dataset=_subset(dataset, run.pending) if run.pending else None,
            ),
            run,
        )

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
    ) -> EvalReport:
        context = dict(
            run_id=run_id,
            dataset_revision=dataset_revision,
            entity_ids=entity_ids,
            checkpoint=checkpoint,
            experiment_id=experiment_id,
            replicate_id=replicate_id,
            framework_version=framework_version,
            config_id=config_id,
        )
        runner, kwargs, run = self._evaluation(dataset, metrics, options, False, context)
        with self._own_metrics(metrics):
            native = runner(**kwargs) if run.pending else None
        return self._commit(run, native.scores if native is not None else [], native)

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
    ) -> EvalReport:
        context = dict(
            run_id=run_id,
            dataset_revision=dataset_revision,
            entity_ids=entity_ids,
            checkpoint=checkpoint,
            experiment_id=experiment_id,
            replicate_id=replicate_id,
            framework_version=framework_version,
            config_id=config_id,
        )
        runner, kwargs, run = await asyncio.to_thread(
            self._evaluation, dataset, metrics, options, True, context
        )
        with self._own_metrics(metrics):
            native = await runner(**kwargs) if run.pending else None
        stop = threading.Event()
        task = asyncio.create_task(
            asyncio.to_thread(
                self._commit, run, native.scores if native is not None else [], native, stop
            )
        )
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            stop.set()
            await task
            raise

    def resume(
        self, checkpoint: str | Path, *, dataset: Any, metrics: Sequence[Any], **options: Any
    ) -> EvalReport:
        path = Path(checkpoint).resolve()
        with _lock(path):
            identity = _read(path)["identity"]
        args = {
            k: identity[k]
            for k in (
                "run_id",
                "entity_ids",
                "experiment_id",
                "dataset_revision",
                "framework_version",
                "replicate_id",
                "config_id",
            )
        }
        return self.evaluate(dataset, metrics=metrics, checkpoint=checkpoint, **args, **options)

    def as_callback(self, **context: Any) -> Any:
        try:
            from langchain_core.callbacks import BaseCallbackHandler
        except ImportError as exc:
            raise ImportError(HINT) from exc
        adapter = self
        if isinstance(context.get("entity_ids"), str):
            raise ValueError("Supply a sequence of stable entity IDs")
        ids = list(context["entity_ids"])
        context["entity_ids"] = ids

        class Collector(BaseCallbackHandler):
            def __init__(self) -> None:
                super().__init__()
                self.lock = threading.RLock()
                self.active: dict[UUID, int] = {}
                self.rows: dict[int, Record | _RowError] = {}

            def on_chain_start(
                self,
                serialized: Any,
                inputs: Any,
                *,
                run_id: UUID,
                metadata: Record | None = None,
                **kwargs: Any,
            ) -> None:
                meta = metadata or {}
                kind = meta.get("type")
                if getattr(kind, "value", kind) != "row":
                    return
                index = meta.get("row_index")
                if type(index) is not int or not 0 <= index < len(ids):
                    raise ValueError("Invalid callback row_index")
                with self.lock:
                    if index in self.active.values() or index in self.rows:
                        return
                    self.active[run_id] = index

            def on_chain_end(self, outputs: Record, *, run_id: UUID, **kwargs: Any) -> None:
                with self.lock:
                    index = self.active.pop(run_id, None)
                    if index is not None:
                        self.rows.setdefault(index, dict(outputs))

            def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
                with self.lock:
                    index = self.active.pop(run_id, None)
                    if index is not None:
                        self.rows[index] = _RowError(f"Native row error: {type(error).__name__}")

            def finish(self) -> EvalReport:
                with self.lock:
                    ordered = [
                        self.rows.get(i, _RowError("No row callback received")) for i in range(len(ids))
                    ]
                run = adapter._open(**context, source="callback", inputs=_digest(ids))
                return adapter._commit(run, [ordered[i] for i in run.pending], None)

            drain = finish

        return Collector()
