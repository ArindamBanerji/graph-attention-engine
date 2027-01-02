# langchain-judgment-evals

LangChain integration for [Judgment Evals](https://rgi.dakshineshwari.net/judgment-evals/), built on the existing GAE `JudgmentMemoryCallback`.

## Installation

```bash
python -m pip install langchain-judgment-evals
```

## Quickstart

Create a JM space with the categories, actions and factors used by your
callback, then attach the callback to a tool-using LangChain chain.

```python
from langchain_judgment_evals import JudgmentEvalsCallback

callback = JudgmentEvalsCallback(
    api_key="your-jm-api-key", space_id="your-space-uuid",
    categories=["default"], actions=["pass", "review"], factors=["quality"],
)
chain.invoke(input, config={"callbacks": [callback]})
```

The callback scores tool-call decisions through the hosted JM API and retains
the issued receipt. After a trusted review, verify the decision with the
existing callback API. For a self-hosted compatible JM deployment, pass
`base_url="https://your-jm-host/jm"`. Use the callback as a context manager to
close a client that it created.

```python
with JudgmentEvalsCallback(
    api_key="your-jm-api-key", space_id="your-space-uuid",
    base_url="https://dlj.dakshineshwari.net/jm",
) as callback:
    chain.invoke(input, config={"callbacks": [callback]})
```

The free Judgment Evals tier includes 10,000 decisions per month. See the
[JE landing page](https://rgi.dakshineshwari.net/judgment-evals/) and the
[JE technical explainer video](https://youtu.be/F_q2NT_MZLw) for the hosted
workflow.

## Compatibility

This package deliberately delegates callback behavior to the public GAE
integration. It does not create a second scoring implementation. The hosted
callback receives the same `api_key`, `space_id`, categories, actions and
factors used by GAE, while this package adds the optional `base_url` override.
