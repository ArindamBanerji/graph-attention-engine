"""R1 adapter contract. Native execution is stubbed except in the installed-extra smoke."""

import asyncio
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch
from uuid import UUID, uuid4

import httpx
import pytest

from gae.integrations import RagasJEAdapter
from gae.integrations import ragas_eval as adapter_module
from graph_attention_engine.hosted import (
    JMAPIError,
    JMAuthError,
    JMClient,
    JMQuotaError,
    JMTimeoutError,
    JMValidationError,
    Verification,
)

SPACE = UUID("11111111-1111-1111-1111-111111111111")
NOW = datetime.now(timezone.utc)


def issued():
    return NS(receipt_id=uuid4(), action="pass", confidence=0.8, tier="PROPOSE")


@pytest.fixture
def jm():
    client = Mock()
    client.list_spaces.return_value = NS(
        items=[
            NS(
                id=SPACE,
                config=NS(
                    name="demo",
                    factors=["accuracy"],
                    actions=["pass", "review"],
                    categories=["accuracy"],
                ),
            )
        ],
        next_cursor=None,
    )
    client.score.side_effect = lambda *a, **kw: issued()

    def verify(space, rid, eid, observed, action, *, factors):
        return Verification.model_validate(
            dict(
                receipt_id=rid,
                evidence_id=eid,
                verdict="CONFIRM",
                resolved_action=action,
                learned=True,
                revision=1,
                gate=dict(
                    category="accuracy", verified=1, alpha=1, q=1, signal=1, theta=20, status="CLOSED"
                ),
            )
        )

    client.verify.side_effect = verify
    return client


def make(client, **kwargs):
    options = dict(space_id=SPACE, category="accuracy", factor_map={"exact": "accuracy"})
    options.update(kwargs)
    with patch.object(adapter_module, "JMClient", return_value=client) as ctor:
        result = RagasJEAdapter(**options)
        ctor.assert_called_once_with(api_key=None, base_url=None, max_retries=2)
    return result


@pytest.fixture
def run(tmp_path):
    return dict(
        checkpoint=tmp_path / "run.json", entity_ids=["a", "b"], run_id="run", dataset_revision="v1"
    )


class Sample:
    def __init__(self, text):
        self.text = text


class Data:
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def to_list(self):
        return [s.text for s in self.samples]


class Metric:
    name = "exact"


@pytest.fixture
def native(monkeypatch):
    module = ModuleType("ragas")
    module.EvaluationDataset, module.SingleTurnSample = Data, Sample
    module.evaluate = Mock(return_value=NS(scores=[{"exact": 0.9}, {"exact": 0.4}]))
    module.aevaluate = AsyncMock(return_value=module.evaluate.return_value)
    monkeypatch.setitem(sys.modules, "ragas", module)
    monkeypatch.setitem(
        sys.modules, "ragas.metrics.base", NS(SingleTurnMetric=Metric, ModeMetric=type("Mode", (), {}))
    )
    monkeypatch.setitem(sys.modules, "datasets", NS(Dataset=type("HF", (), {})))
    return module


def data():
    return Data([Sample("private-one"), Sample("private-two")])


def test_optional_dependency(monkeypatch, jm, run):
    monkeypatch.setitem(sys.modules, "ragas", None)
    with pytest.raises(ImportError, match=r"graph-attention-engine\[ragas\]"):
        make(jm).evaluate(data(), metrics=[Metric()], **run)
    jm.score.assert_not_called()


@pytest.mark.parametrize(
    "opts", [{}, {"space_id": "bad"}, {"space_name": " "}, {"space_id": SPACE, "space_name": "x"}]
)
def test_space_selectors(opts):
    with patch.object(adapter_module, "JMClient") as ctor, pytest.raises(ValueError):
        RagasJEAdapter(**opts)
    ctor.assert_not_called()


@pytest.mark.parametrize("ending", ["found", "duplicate", "missing", "cycle"])
def test_lookup(jm, ending):
    space = jm.list_spaces.return_value.items[0]
    jm.list_spaces.side_effect = [
        NS(items=[space] if ending == "duplicate" else [], next_cursor="cursor"),
        NS(
            items=[] if ending == "missing" else [space],
            next_cursor="cursor" if ending == "cycle" else None,
        ),
    ]
    with patch.object(adapter_module, "JMClient", return_value=jm):
        if ending == "found":
            assert RagasJEAdapter(space_name="demo").space_id == SPACE
        else:
            with pytest.raises((ValueError, RuntimeError)):
                RagasJEAdapter(space_name="demo")
            jm.close.assert_called_once()


def test_native_forwarding(jm, run, native):
    a = make(jm)
    callbacks = []
    opts = dict(
        llm=object(),
        embeddings=object(),
        callbacks=callbacks,
        experiment_name="native",
        run_config=object(),
        token_usage_parser=object(),
        raise_exceptions=True,
        column_map={},
        show_progress=False,
        batch_size=1,
        allow_nest_asyncio=False,
    )
    dataset, metrics = data(), [Metric()]
    report = a.evaluate(dataset, metrics=metrics, **run, **opts)
    native.evaluate.assert_called_once_with(
        dataset=dataset, metrics=metrics, return_executor=False, **opts
    )
    assert native.evaluate.call_args.kwargs["callbacks"] is not callbacks
    assert report.native_result is native.evaluate.return_value
    assert [r["entity_id"] for r in report.receipts] == ["a", "b"]
    assert jm.score.call_args_list[0].args[:3] == (SPACE, "accuracy", {"accuracy": 0.9})
    assert "private-one" not in run["checkpoint"].read_text()
    with pytest.raises(ValueError):
        a.evaluate(dataset, metrics=metrics, return_executor=True, **run)
    with pytest.raises(ValueError):
        a.evaluate(Data([object()]), metrics=metrics, **run)


def test_mapping_and_categories(jm, run):
    jm.list_spaces.return_value.items[0].config.factors = ["relevancy", "recall"]
    scores = [{"answer_relevancy": 0.6, "context_recall(mode=x)": 0.7}] * 2
    a = make(jm, factor_map=None, category=None)
    assert a.ingest(scores, **run).progress == {"invalid_metric": 2}
    b = make(jm, factor_map={"answer_relevancy": "relevancy", "context_recall(mode=x)": "recall"})
    assert b.ingest(scores, **dict(run, checkpoint=run["checkpoint"].with_suffix(".ok"))).progress == {
        "scored": 2
    }
    with pytest.raises(ValueError, match="vector"):
        make(jm)


@pytest.mark.parametrize("bad", [{}, {"exact": float("nan")}, {"exact": 1.01}, {"exact": True}])
def test_invalid_row(jm, run, bad):
    report = make(jm).ingest([bad, {"exact": 0}], **run)
    assert report.failures[0]["reason"] and report.receipts[0]["payload"]["factors"] == {"accuracy": 0}
    assert "NaN" not in run["checkpoint"].read_text()
    assert jm.score.call_count == 1


def test_cardinality_and_duplicate(jm, run, native):
    a = make(jm)
    with pytest.raises(ValueError, match="Duplicate"):
        a.evaluate(data(), metrics=[Metric(), Metric()], **run)
    native.evaluate.return_value = NS(scores=[{"exact": 0.4}])
    with pytest.raises(ValueError, match="cardinality"):
        a.evaluate(data(), metrics=[Metric()], **run)
    with pytest.raises(ValueError):
        a.ingest([{}, {}], **dict(run, entity_ids=["a", "a"]))
    jm.score.assert_not_called()


def test_cross_framework_identity(jm, run):
    a = make(jm)
    x = a.ingest([{"exact": 1}] * 2, experiment_id="experiment", **run).receipts[0]
    y = a.ingest(
        [{"exact": 1}] * 2,
        framework="custom",
        **dict(
            run, run_id="r/2", entity_ids=["b", "a"], checkpoint=run["checkpoint"].with_suffix(".two")
        ),
    ).receipts[1]
    xt, yt = (r["payload"]["reference"]["reference_tags"] for r in (x, y))
    assert xt[0] == yt[0] and xt[1] != yt[1] and x["key"] != y["key"]
    assert "framework-ragas" in xt and "framework-ragas" not in yt
    assert "framework-custom" in yt
    assert UUID(x["key"]) and all(len(t) <= 64 and t.isascii() for t in xt + yt)
    for opt in ({"experiment_id": " "}, {"replicate_id": 1}):
        with pytest.raises(ValueError):
            a.ingest([{"exact": 1}] * 2, **run, **opt)


def test_replay_legacy_request(jm, run):
    adapter = make(jm)
    inputs = [{"exact": .6}] * 2
    initial = adapter.ingest(inputs, **run)
    saved = json.loads(run["checkpoint"].read_text())
    del saved["identity"]["reference_format"]
    for legacy in saved["rows"]:
        reference = legacy["payload"]["reference"]
        reference["reference_id"] = legacy["key"]
        reference["reference_tags"] = [
            tag.split("-hx_", 1)[0] + "-" + tag.split("-hx_", 1)[1].translate(
                str.maketrans("ghijklmnopqrstuv", "0123456789abcdef"))
            if "-hx_" in tag else tag for tag in reference["reference_tags"]
        ]
    row = saved["rows"][1]
    legacy_reference = row["payload"]["reference"]
    row.pop("receipt_id")
    row["status"] = "uncertain"
    run["checkpoint"].write_text(json.dumps(saved))
    jm.score.reset_mock()
    recovered = adapter.ingest(inputs, **run)
    assert recovered.receipts[0]["receipt_id"] == initial.receipts[0]["receipt_id"]
    args, kwargs = jm.score.call_args
    assert args[3] == legacy_reference and str(kwargs["idempotency_key"]) == row["key"]
    assert jm.score.call_count == 1


@pytest.mark.parametrize("status,end", [(429, 200), (503, 200), (429, 429), (503, 503)])
def test_transport(run, status, end):
    calls = []

    def handle(req):
        if req.method == "GET":
            return httpx.Response(
                200,
                json=dict(
                    items=[
                        dict(
                            id=str(SPACE),
                            revision=0,
                            config=dict(
                                name="demo",
                                categories=["accuracy"],
                                actions=["pass", "review"],
                                factors=["accuracy"],
                                oracle_policy="reported",
                            ),
                        )
                    ],
                    next_cursor=None,
                ),
            )
        calls.append((req.headers["Idempotency-Key"], req.content))
        code = end if len(calls) == 3 else status
        body = (
            dict(
                receipt_id=str(uuid4()),
                category="accuracy",
                action="pass",
                confidence=1,
                ranked=[],
                tier="PROPOSE",
                revision=1,
            )
            if code == 200
            else {}
        )
        return httpx.Response(code, json=body, headers={"Retry-After": "2"})

    client = JMClient(api_key="test", base_url="https://test.invalid", max_retries=2)
    client._http.client.close()
    client._http.client = httpx.Client(
        transport=httpx.MockTransport(handle), base_url="https://test.invalid"
    )
    with patch.object(adapter_module, "JMClient", return_value=client), patch(
        "graph_attention_engine.hosted._http.time.sleep"
    ) as sleep:
        with RagasJEAdapter(space_id=SPACE, category="accuracy", factor_map={"exact": "accuracy"}) as a:
            result = a.ingest([{"exact": 1}], **dict(run, entity_ids=["a"]))
    assert len(calls) == 3 and len(set(calls)) == 1
    assert result.progress == ({"scored": 1} if end == 200 else {"uncertain": 1})
    assert [c.args[0] for c in sleep.call_args_list] == ([2, 2] if status == 429 else [0.5, 1])


@pytest.mark.parametrize(
    "exc,expected",
    [
        (JMAuthError(401, {}), {"scored": 1, "terminal": 1, "unattempted": 1}),
        (JMQuotaError(402, {}), {"scored": 1, "terminal": 1, "unattempted": 1}),
        (JMValidationError(), {"scored": 2, "terminal": 1}),
    ],
)
def test_partial(jm, run, exc, expected):
    jm.score.side_effect = [issued(), exc, issued()]
    assert (
        make(jm).ingest([{"exact": 1}] * 3, **dict(run, entity_ids=["a", "b", "c"])).progress == expected
    )


def test_uncertain_restart(jm, run):
    jm.score.side_effect = [issued(), JMTimeoutError(), issued()]
    args = [{"exact": 1}, {"exact": 0.1}]
    assert make(jm).ingest(args, **run).progress == {"scored": 1, "uncertain": 1}
    report = make(jm).ingest(args, **run)
    assert report.progress == {"scored": 2}
    assert jm.score.call_args_list[1] == jm.score.call_args_list[2]
    make(jm).ingest(args, **run)
    assert jm.score.call_count == 3
    with pytest.raises(ValueError, match="input mismatch"):
        make(jm).ingest([{"exact": 0.99}, args[1]], **run)
    assert jm.score.call_count == 3


def test_native_subset_resume(jm, run, native):
    a = make(jm)
    native.evaluate.side_effect = [
        NS(scores=[{"exact": 0.5}, {"exact": float("nan")}]),
        NS(scores=[{"exact": 1}]),
    ]
    a.evaluate(data(), metrics=[Metric()], **run)
    report = a.resume(run["checkpoint"], dataset=data(), metrics=[Metric()])
    assert report.progress == {"scored": 2}
    assert native.evaluate.call_args.kwargs["dataset"].to_list() == ["private-two"]
    for opts in [dict(dataset_revision="new"), dict(config_id="other")]:
        with pytest.raises(ValueError, match="mismatch"):
            a.evaluate(data(), metrics=[Metric()], **dict(run, **opts))
    with pytest.raises(ValueError, match="mismatch"):
        a.evaluate(Data([Sample("new"), Sample("private-two")]), metrics=[Metric()], **run)


async def test_async_cancel(jm, run, native):
    started, release = threading.Event(), threading.Event()

    def block(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return issued()

    jm.score.side_effect = block
    a = make(jm)
    task = asyncio.create_task(a.aevaluate(data(), metrics=[Metric()], **run))
    assert await asyncio.to_thread(started.wait, 5)
    task.cancel()
    # Deliver cancellation on the loop before unblocking the in-flight HTTP call.
    asyncio.get_running_loop().call_soon(release.set)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [r["status"] for r in json.loads(run["checkpoint"].read_text())["rows"]] == [
        "scored",
        "unattempted",
    ]
    native.aevaluate.assert_awaited_once()


def test_callback_interleave(jm, run):
    with pytest.raises(ValueError, match="sequence"):
        make(jm).as_callback(**dict(run, entity_ids="ab"))
    cb = make(jm).as_callback(**run)
    first, second, nested = uuid4(), uuid4(), uuid4()
    for rid, meta in [
        (first, {"type": "row", "row_index": 0}),
        (second, {"type": "row", "row_index": 1}),
        (nested, {"type": "metric", "row_index": 0}),
    ]:
        cb.on_chain_start({}, {}, run_id=rid, metadata=meta)
    cb.on_chain_end({"exact": 1}, run_id=nested)
    inherited = uuid4()
    cb.on_chain_start(
        {}, {}, run_id=inherited, parent_run_id=first, metadata={"type": "row", "row_index": 0}
    )
    cb.on_chain_end({"exact": 1}, run_id=inherited)
    cb.on_chain_end({"exact": 0.7}, run_id=second)
    cb.on_chain_end({"exact": 0}, run_id=second)
    cb.on_chain_error(ValueError("private"), run_id=first)
    jm.score.assert_not_called()
    partial = cb.drain()
    assert partial.progress == {"invalid_metric": 1, "scored": 1}
    assert partial.failures[0]["reason"] == "Native row error: ValueError"
    assert "private" not in run["checkpoint"].read_text()
    assert cb.finish().receipts[0]["raw_metrics"] == {"exact": 0.7}
    jm.score.assert_called_once()


@pytest.mark.parametrize(
    "enabled,action,count", [(False, "pass", 0), (True, None, 0), (True, "review", 1)]
)
def test_verification(jm, run, enabled, action, count):
    label = Mock(return_value=action)
    a = make(jm, ground_truth_fn=label, auto_verify=enabled)
    receipt = a.ingest([{"exact": 0.6}], **dict(run, entity_ids=["a"])).receipts[0]
    assert jm.verify.call_count == count and label.call_count == int(enabled)
    if count:
        assert jm.verify.call_args.args[4] == "review"
        return
    args = dict(
        executed_action="pass", observed_at=NOW, evidence_id="human-1", factors={"accuracy": 0.6}
    )
    for invalid in [
        dict(executed_action="unknown"),
        dict(observed_at=NOW.replace(tzinfo=None)),
        dict(factors={"accuracy": 0.1}),
    ]:
        with pytest.raises(ValueError):
            a.verify(receipt["receipt_id"], **dict(args, **invalid))
    verify = jm.verify.side_effect
    jm.verify.side_effect = JMTimeoutError()
    with pytest.raises(JMTimeoutError):
        a.verify(receipt["receipt_id"], **args)
    jm.verify.side_effect = verify
    assert a.verify(receipt["receipt_id"], **args).evidence_id == "human-1"
    assert jm.verify.call_args_list[0] == jm.verify.call_args_list[1]
    a.verify(receipt["receipt_id"], **args)
    assert jm.verify.call_count == 2


def test_jev_lifecycle(jm):
    with make(jm) as a:
        for delta in [-0.1, 0.0, None]:
            jm.jev.return_value.delta = delta
            assert a.jev_summary() == delta
        jm.jev.side_effect = JMAPIError(403, {})
        with pytest.raises(JMAPIError):
            a.jev_summary()
    a.close()
    jm.close.assert_called_once()
    with pytest.raises(RuntimeError):
        a.jev_summary()


def test_concurrent_writers(jm, run):
    a = make(jm)

    def process(_):
        return a.ingest([{"exact": 1}] * 2, **run).receipts

    with ThreadPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(process, range(8)))
    assert all(rows == result[0] for rows in result)
    assert jm.score.call_count == 2
    assert json.loads(run["checkpoint"].read_text())["rows"] == result[0]


def test_atomic_failure(jm, run):
    adapter = make(jm)
    original = adapter_module.os.replace

    def interrupt(tmp, path):
        if path.exists():
            raise OSError("interrupted replacement")
        return original(tmp, path)

    with patch.object(adapter_module.os, "replace", side_effect=interrupt), pytest.raises(OSError):
        adapter.ingest([{"exact": 1}] * 2, **run)
    assert all(r["status"] == "unattempted" for r in json.loads(run["checkpoint"].read_text())["rows"])
    assert {p.name for p in run["checkpoint"].parent.iterdir()} <= {"run.json", "run.json.lock"}
    jm.score.assert_not_called()
    assert adapter.ingest([{"exact": 1}] * 2, **run).progress == {"scored": 2}


def test_trusted_verification_retry(jm, run):
    adapter = make(jm, auto_verify=True, ground_truth_fn=lambda _: "pass")
    verify = jm.verify.side_effect
    jm.verify.side_effect = JMTimeoutError()
    args = dict(run, entity_ids=["a"])
    assert adapter.ingest([{"exact": 1}], **args).progress == {"verification_failed": 1}
    jm.verify.side_effect = verify
    result = adapter.ingest([{"exact": 1}], **args)
    assert result.progress == {"scored": 1} and result.failures == []
    assert jm.verify.call_args_list[0] == jm.verify.call_args_list[1]
    jm.score.assert_called_once()


def test_native_error_and_resume(jm, run, native):
    adapter = make(jm)
    error = RuntimeError("private native diagnostic")
    native.evaluate.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        adapter.evaluate(data(), metrics=[Metric()], **run)
    assert caught.value is error
    assert "private" not in run["checkpoint"].read_text()
    jm.score.assert_not_called()
    native.evaluate.side_effect = None
    assert adapter.resume(run["checkpoint"], dataset=data(), metrics=[Metric()]).progress == {
        "scored": 2
    }
