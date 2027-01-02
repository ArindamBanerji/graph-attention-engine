import numpy as np

from gae import EpochAwareLocalState, EpochReadContract, ProfileScorer


def test_epoch_activation_resets_profile_scorer() -> None:
    scorer = ProfileScorer(mu=np.full((1, 2, 2), 0.2), actions=["allow", "deny"])
    scorer.decision_count = 9
    state = EpochAwareLocalState(scorer)
    state.activate(EpochReadContract(2, None, np.full((1, 2, 2), 0.8), ("f0", "f1"), {}, 0))
    assert state.epoch == 2
    assert scorer.decision_count == 0
    assert np.allclose(scorer.mu, 0.8)
