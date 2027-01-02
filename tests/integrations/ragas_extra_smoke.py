"""Run from the repository root with the installed ragas extra."""

import asyncio
import os
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

os.environ["RAGAS_DO_NOT_TRACK"] = "true"
os.environ.pop("OPENAI_API_KEY", None)
from ragas import EvaluationDataset, evaluate
from ragas.metrics import ExactMatch
from datasets import Dataset
from gae.integrations import RagasJEAdapter
from graph_attention_engine.hosted import Verification

readme = Path("README.md").read_text(encoding="utf-8").split("## Judgment Evals with Ragas")[1]
example = re.search(r"```python\n(.*?)\n```", readme, re.S)[1]
jm = Mock()
jm.list_spaces.return_value = SimpleNamespace(
    next_cursor=None,
    items=[
        SimpleNamespace(
            id=uuid4(),
            config=SimpleNamespace(
                name="rag-demo",
                categories=["accuracy"],
                actions=["pass", "review"],
                factors=["exact_match"],
            ),
        )
    ],
)
jm.score.side_effect = lambda *a, **kw: SimpleNamespace(
    receipt_id=uuid4(), action="pass", confidence=0.8, tier="PROPOSE"
)
with tempfile.TemporaryDirectory() as folder, patch(
    "gae.integrations.ragas_eval.JMClient", return_value=jm
):
    cwd = os.getcwd()
    try:
        os.chdir(folder)
        scope = {}
        exec(example, scope)
        assert scope["report"].native_result.scores == [{"exact_match": 1.0}]
        with RagasJEAdapter(
            space_name="rag-demo", category="accuracy", factor_map={"exact_match": "exact_match"}
        ) as a:
            args = dict(
                run_id="async", checkpoint="async.json", dataset_revision="v1", entity_ids=["id"]
            )
            hf = Dataset.from_list([{"response": "Paris", "reference": "Paris"}])
            assert asyncio.run(a.aevaluate(hf, metrics=[ExactMatch()], **args)).receipts
            cb = a.as_callback(**dict(args, run_id="cb", checkpoint="cb.json"))
            evaluate(EvaluationDataset.from_list(hf.to_list()), metrics=[ExactMatch()], callbacks=[cb])
            assert cb.finish().receipts[0]["raw_metrics"] == {"exact_match": 1.0}
        assert jm.score.call_count == 3
    finally:
        os.chdir(cwd)
print("README, native async HF dataset and real Ragas callback passed")

guide = Path("docs/ragas-quickstart.md").read_text(encoding="utf-8")
blocks = re.findall(r"```python\n(.*?)\n```", guide, re.S)
assert len(blocks) == 10
spaces = []
jm.list_spaces.return_value.items = spaces


def create_space(**config):
    space = SimpleNamespace(id=uuid4(), config=SimpleNamespace(**config))
    spaces.append(space)
    return space


def verify(space_id, receipt_id, evidence_id, observed_at, action, **options):
    return Verification.model_validate(dict(
        receipt_id=receipt_id, evidence_id=evidence_id, verdict="CONFIRM", resolved_action=action,
        learned=False, revision=1, gate=dict(category="accuracy", verified=1, alpha=1,
                                             q=1, signal=1, theta=23.53, status="CLOSED")))


def compare(url, *, headers, json, timeout):
    assert url == "http://jm.test/v1/runs/compare"
    assert json["space_id"] == str(spaces[0].id)
    expected = []
    for name in ("report", "trusted_report"):
        tags = scope[name].receipts[0]["payload"]["reference"]["reference_tags"]
        expected.append(next(t.removeprefix("run-") for t in tags if t.startswith("run-")))
    assert json["run_ids"] == expected and len(set(expected)) == 2
    result = Mock()
    result.json.return_value = {"matched_count": 1, "agreements": 1, "per_factor_correlation": {"exact_match": None}}
    return result


jm.create_space.side_effect = create_space
jm.verify.side_effect = verify
scope = {}
with tempfile.TemporaryDirectory() as folder, patch("gae.integrations.ragas_eval.JMClient", return_value=jm), \
        patch("graph_attention_engine.hosted.JMClient") as factory, patch("httpx.post", side_effect=compare) as post, \
        patch("builtins.input", return_value="2026-12-31T12:30:00+00:00"), \
        patch.dict(os.environ, JM_API_KEY="fixture", JM_BASE_URL="http://jm.test"):
    factory.return_value.__enter__.return_value = jm
    try:
        os.chdir(folder)
        for block in blocks:
            exec(block, scope)
        assert jm.verify.call_count == 2
        assert len(scope["pipeline_report"].receipts) == 2
        assert scope["quality_report"].receipts[0]["payload"]["factors"] == {"faithfulness": .8, "recall": .6}
        post.assert_called_once()
    finally:
        os.chdir(cwd)
print("All ten quickstart Python examples passed with installed Ragas and fixture JM")
