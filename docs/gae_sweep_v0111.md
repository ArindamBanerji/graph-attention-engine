# GAE 0.11.1 pre-release review

**Recommendation — CONDITIONAL.** The wheel passes the release tests and preserves the public module inventory. Ship the implementation with benchmark claims scoped to the reconstructed fixtures. The original RD-1 and margin results require the archived data. Deployments requiring a quadratic worst-case scoring or update bound should hold adoption pending a different factorization strategy or a measured dimension limit.

| Category | Findings | Fixed | Reviewed files |
| --- | ---: | ---: | --- |
| Correctness | 9 | 9 | All five marginal modules, both marginal test files, architecture §§3–6 and 8 |
| Type safety | 2 | 2 | All 47 files under `gae/`, both marginal test files, `pyproject.toml` |
| API compatibility | 1 | 1 | Both package initializers, 0.11.0 and 0.11.1 wheel module inventories, export declarations and runtime imports |
| Test coverage and isolation | 3 | 1 | All files under `tests/` listed below, architecture §13 |
| Documentation | 1 | 1 | Public signatures, method and module docstrings in the five marginal modules |
| Packaging | 3 | 3 | `pyproject.toml`, `MANIFEST.in`, `LICENSE`, package trees, prior distribution, final sdist and wheel |
| Security | 1 | 1 | Both Python package trees, with file access reviewed in `bootstrap.py`, `store.py`, `profile_scorer.py` and `integrations/mcp_cli.py` |
| Performance | 3 | 1 | All five marginal modules, with numerical hot paths in the scorer and safety contract |
| **Total** | **23** | **19** | **0 P0, 9 P1 fixed, 10 P2 fixed, 4 P3 open** |

## Findings

Line references identify the reviewed release source.

| ID | Severity | File and line | Observation and disposition |
| --- | --- | --- | --- |
| C1 | P1 | `gae/marginal_scorer.py:116`, `:188` | A failed fit or update could partly replace working statistics. Stage counts, means, scatter and derived state, then publish after all numerical checks succeed. |
| C2 | P1 | `gae/marginal_scorer.py:420` | A missing class coordinate could borrow a fallback centroid. Require observed support for every class coordinate before marking a model ready. |
| C3 | P1 | `gae/marginal_scorer.py:391` | A floor in raw covariance units could change scores under diagonal rescaling. Apply the floor in declared schema units and persist their scales. Existing states default to unit scales. |
| C4 | P1 | `gae/marginal_scorer.py:298` | Deserialization accepted contradictory support arrays or invalid covariance. Check integral counts, totals, pair symmetry, diagonals, dimension bounds, covariance symmetry and positive definiteness. |
| C5 | P1 | `gae/shadow_evaluator.py:113` | The qualification split and frozen confirmation floors differed from the design. Fit on the first half, tune on the next quarter and confirm on the rest. Check all classes for support first and apply the protected and macro tolerances. |
| C6 | P2 | `gae/shadow_evaluator.py:132` | Insufficient fit support produced inconsistent holdout coverage and abstentions. Both now describe the same holdout population. |
| C7 | P1 | `gae/safety_contract.py:131` | An indistinguishable class pair could erase legitimate evidence from other pairs. Omit joint zero separations and fail closed on contradictory or invalid ratios. Wilson bounds also validate their input counts. |
| C8 | P1 | `gae/safety_contract.py:121` | The third action implicitly acquired the escalation floor in arbitrary schemas. Apply that floor only to the supplied escalation index and validate it. |
| C9 | P2 | `gae/missing_data_policy.py:38` | A caller could mutate the supplied floor map after validation, and an unknown action could survive construction of the scorer. Copy the map and check the configured action names. |
| T1 | P1 | `gae/marginal_scorer.py:19`, `gae/shadow_evaluator.py:70`, `gae/safety_contract.py:18` | Bare ndarray annotations and inferred Any returns failed strict mypy. Added explicit array types and narrowed the NumPy boundary returns. |
| T2 | P2 | `gae/evolution.py:545`, `gae/learning.py:451`, `gae/primitives.py:42`, `gae/snr.py:38`, `gae/synthetic.py:90` | The package-wide check had 14 legacy errors. Narrowed optional state, used the intended numeric types and scoped the erf fallback to its consumer. |
| A1 | P2 | `gae/__init__.py:55` | Runtime version identified an older release. Aligned it with distribution metadata. |
| Q1 | P2 | `tests/test_marginal_scorer.py:133`, `:219`, `:351` | Three tests could pass without exercising the asserted behavior. Compare public scores with the oracle, inject the masked sentinel and check counts, and make the prior choose the higher-index majority. Added independent regressions for failed writes, schema units and checkpoint corruption. |
| Q2 | P3 open | `tests/test_marginal_safety.py:1`, `:154` | Benchmark inputs reconstruct the archived experiments. Keep RD-1 and the original 99% at 80% coverage claims qualified until the original arrays and unrounded results are available. The reconstructed margin assertion remains 98.5%. |
| Q3 | P3 open | `tests/test_score_edge_cases.py:15`, `tests/test_profile_scorer.py:323` | Legacy tests use process-global random draws, including some without local seeds. The new suites use fixed seeds. A passing run does not establish order independence across all historical tests. |
| D1 | P2 | `gae/marginal_scorer.py:1`, `gae/shadow_evaluator.py:1`, `gae/safety_contract.py:1`, `gae/missing_data_policy.py:1`, `gae/scoring_result.py:1` | Added usage examples to the public modules. Signatures supply parameter and return types. Method docstrings describe the operation and return semantics. |
| B1 | P1 | `pyproject.toml:65`, `graph_attention_engine/__init__.py:1` | A build from the release commit omitted the previously shipped optional SDK and integrations namespace. Restored the 0.11.0 distribution sources and their compatibility tests. Included test support for the hosted SDK. |
| B2 | P2 | `pyproject.toml:2` | The declared build backend minimum predated support for the project license metadata. Raised the build-only minimum to setuptools 77.0.3. |
| B3 | P2 | `MANIFEST.in:1` | Default source archive collection missed nested test support and the legacy compatibility fixture. Include them in the sdist. The wheel contains package code and metadata only. |
| S1 | P2 | `gae/profile_scorer.py:1478` | The legacy pickle loader lacked an explicit trust boundary. Documented that its caller must supply trusted local state. The marginal scorer uses numeric state dictionaries. |
| F1 | P2 | `gae/marginal_scorer.py:150`, `:239`, `:371` | Repeated class solves, duplicate conditioning solves and Python pair loops added work. Batch right-hand sides by mask and vectorize the pairwise Welford recurrence. |
| F2 | P3 open | `gae/marginal_scorer.py:150`, `:391`, `gae/safety_contract.py:151` | Exact dense factorization costs cubic time on a new mask and the update repairs a full covariance. Decision-time evidence also repeats factorizations across action pairs. Caching would require safe invalidation, including for externally mutable model arrays. No unconditional quadratic guarantee. |
| F3 | P3 open | `gae/safety_contract.py:62` | The replay set grows with unique receipts. Eviction would let old receipts earn evidence again. Use a durable deduplication boundary for long-lived workers before introducing bounded retention. |

## Verification

- Python 3.11.4 on Windows, NumPy 1.26.4. Full suite after the fixes: **1,617 passed, 1 skipped**, 13,974 warnings. The existing fake-agent integration is marked skipped for the removed LangChain Pydantic v1 interface. Focused suite: **94 passed**, up from 89 in the pre-change targeted run. Some related fixes were verified together. The counts are from the release worktree.
- Coverage.py with branch measurement reported **87% combined** across the five new modules. Scorer 86%, policy 83%, safety 87%, scoring result 100%, shadow 87%. Uncovered paths include invalid constructor arguments, corrupted matrix exceptions and the shadow macro-floor failure. The two focused files also passed in reverse order before the final two validation tests were added.
- Comparing collection with the primary developer checkout identified three unrelated, uncommitted entity adapter/store cases there. The release worktree starts at `0b5cf64` and exercises the separately restored published SDK. The counts above describe this branch.
- Strict mypy passed for all five new modules. Configured mypy passed on all 47 GAE modules and on the changed marginal tests. Runtime export checks found 138 distinct available names in the development environment and 135 in the minimal install; the three conditional exports depend on extras.
- Proofs 1, 4, 6, 7 and 8 cover identity-metric parity, diagonal rescaling and translation, nested masks, dense Mahalanobis agreement and masked-payload independence. Proofs 2, 3, 5 and 12 run the seeded Gaussian, RD-1, geometry and margin benchmarks. Proofs 9–11 cover sticky rollback, chronological shadow evaluation and verified effective volume. Archived experiment provenance limits are recorded in Q2.
- Verified conditional Gaussian mean and Schur variance, all-missing and all-observed display, singular and sparse pair estimates, insufficient observations, nonfinite observed values, one row per action, missing training classes, tied priors, replay, abstention and insufficient class support. Checkpoints store sufficient statistics proportional to actions × factors², independent of training record count. Applications accepting external state should bound dimensions and payload size before allocating arrays.
- Local path and credential scans covered production Python sources. The only pickle deserialization match is the legacy trusted-state loader. The inspected CLI paths are caller-specified. No hardcoded credential signature or dynamic eval/exec call was identified in these packages. The hosted client reads its key from caller configuration or the environment. This source review did not exercise remote services.
- Isolated build produced an sdist and a 63-entry wheel. The rebuilt wheel retained every prior Python module and every prior unconditional export, adding five modules and seven exports. It contained no test tree, bytecode, fixture pickle or build tree. Force-installing into a venv from local wheels with NumPy 2.4.6 passed `pip check` and isolated-mode legacy and new imports from site-packages. NumPy remains the sole mandatory runtime dependency. Other declared Python versions were not exercised here.
- The prior source distribution used for compatibility had SHA-256 `ef3c795d197d54567ed7e60e3be7f95449d1b5e8819b482e3c6f84d38db9208a`. Final `graph_attention_engine-0.11.1-py3-none-any.whl` SHA-256 **`776ddbb9892f2fa058a5f6755459b8e6ded9b56a81ec6c760fd77678545740f4`**.
- A one-thread local timing sample (two actions, 128 seeded rows, complete mask, best of three 100-call runs) took 36/132, 56/282 and 83/737 microseconds per score/update at 8, 32 and 64 factors respectively. These timings are workload observations. F2 describes the asymptotic bound.

## Inspection inventory

The correctness review followed every function in the five marginal modules and compared them with the JM mirror of `docs/design/rgi_jepa_architecture_v8.md`. The other production files received package-wide static checks, source scans, inventory comparison or test execution as indicated in the category table. Entries below are relative to their bold directory.

**gae/**

`__init__.py`, `ablation.py`, `agentevolver.py`, `batch_pipeline.py`, `bootstrap.py`, `calibration.py`, `contracts.py`, `convergence.py`, `covariance.py`, `dk_estimator.py`, `enrichment_advisor.py`, `evaluation.py`, `events.py`, `evolution.py`, `factors.py`, `glvq_scorer.py`, `integrations/__init__.py`, `integrations/airflow.py`, `integrations/langchain.py`, `integrations/mcp_cli.py`, `integrations/mcp.py`, `judgment.py`, `kernel_selector.py`, `kernels.py`, `learning.py`, `marginal_scorer.py`, `metrics.py`, `missing_data_policy.py`, `novelty.py`, `oracle.py`, `primitives.py`, `profile_scorer.py`, `referral.py`, `safety_contract.py`, `scoring_result.py`, `scoring.py`, `shadow_evaluator.py`, `shrinkage.py`, `snr.py`, `state/__init__.py`, `state/memory_backend.py`, `state/pg_backend.py`, `state/protocol.py`, `state/redis_backend.py`, `store.py`, `synthetic.py`, `two_phase.py`

**graph_attention_engine/**

`__init__.py`, `hosted/__init__.py`, `hosted/_http.py`, `hosted/client.py`, `hosted/errors.py`, `hosted/models.py`, `integrations/__init__.py`, `integrations/langchain/__init__.py`, `integrations/langchain/callback.py`

**tests/**

`__init__.py`, `state/__init__.py`, `state/test_pg.py`, `state/test_protocol.py`, `state/test_redis.py`, `test_ablation.py`, `test_adversarial_inputs.py`, `test_agentevolver.py`, `test_airflow_integration.py`, `test_api_contract.py`, `test_backward_compat.py`, `test_batch_pipeline.py`, `test_bootstrap.py`, `test_calibration.py`, `test_conservation_monitor.py`, `test_conservation_state_machine.py`, `test_consumer_contracts.py`, `test_consumer_roundtrip.py`, `test_contracts.py`, `test_convergence.py`, `test_covariance.py`, `test_deferred_math_invariants.py`, `test_determinism.py`, `test_diagonal_kernel.py`, `test_dk_estimator.py`, `test_entropy_edge_cases.py`, `test_evaluation.py`, `test_events.py`, `test_evolution.py`, `test_factors.py`, `test_fw04_integration.py`, `test_fw05_phase_a_gate.py`, `test_fw08_checkpoint.py`, `test_fw09_phase_b_gate.py`, `test_fw13_build_scorer_strategy.py`, `test_generic_domains.py`, `test_glvq_preference.py`, `test_glvq_scorer.py`, `test_harness_validation.py`, `test_hosted/conftest.py`, `test_hosted/test_client.py`, `test_hosted/test_optional_import.py`, `test_judgment.py`, `test_kernel_properties.py`, `test_kernel_selector.py`, `test_kernels.py`, `test_langchain_integration.py`, `test_learning.py`, `test_marginal_safety.py`, `test_marginal_scorer.py`, `test_mathematical_properties.py`, `test_mcp_integration.py`, `test_metrics.py`, `test_novelty.py`, `test_numerical_stability.py`, `test_oracle.py`, `test_primitives.py`, `test_profile_scorer.py`, `test_public_langchain_integration.py`, `test_recommend_edge_cases.py`, `test_referral.py`, `test_score_edge_cases.py`, `test_scorer_backend.py`, `test_scoring.py`, `test_sdk_models.py`, `test_serialization.py`, `test_setter_edge_cases.py`, `test_shape_contracts.py`, `test_shrinkage.py`, `test_snr.py`, `test_soc_integration.py`, `test_status_dashboard.py`, `test_store.py`, `test_sweep_fixes.py`, `test_synthetic.py`, `test_two_phase.py`, `test_update_edge_cases.py`, `test_val01_conservation_coord_descent.py`, `test_weight_provenance.py`
