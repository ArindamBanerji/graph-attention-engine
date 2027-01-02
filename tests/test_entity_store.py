"""Local expression parity and epoch-contract proof tests."""
import numpy as np

from gae import EpochAwareLocalState, EpochReadContract, ExpressionAdapter, ProfileScorer


def test_expression_adapter_matches_golden_vectors() -> None:
    adapter = ExpressionAdapter({
        "scaled": {"type": "linear_scale", "field": "x", "min": 0, "max": 10},
        "ratio": {"type": "ratio", "numerator": "a", "denominator": "b"},
        "change": {"type": "delta", "field": "x"},
    })
    assert adapter.evaluate({"x": 5, "a": 2, "b": 4}, {"x": 3}) == {"scaled": 0.5, "ratio": 0.5, "change": 1.0}


def test_epoch_contract_contains_required_read_fields() -> None:
    contract = EpochReadContract(3, [0.5, 0.5], [0.5, 0.5], ("a", "b"), {"a": True}, 7)
    assert (contract.epoch, contract.axis_order, contract.surviving_final_count) == (3, ("a", "b"), 7)
