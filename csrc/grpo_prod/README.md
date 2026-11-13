# grpo_prod: C++/libtorch port of Alkera's production GRPO loss/advantage path

Scope (vs Alkera `verl/trainer/ppo/core_algos.py`, `rollout_corr_helper.py`, `main_ppo_sync.py`):
`compute_policy_loss_bypass_mode` (+ vanilla PPO-clip/dual-clip, reinforce, agg_loss modes),
`compute_rollout_correction_and_rejection_mask`, compact/detailed off-policy metrics, `apply_bypass_mode`,
`compute_rollout_correction_and_add_to_batch`, `compute_advantage_for_multi_trajectories` (+ process advantages,
curriculum EMA weighting), analytic dL/dlogprob for every loss and KL k1/k2/k3/abs (+ `+` variants), packed
variable-length (`cu_seqlens`) variants of all of them, and zero-copy row views in data_proto.

Build / test (CPU only, libtorch only, no Python at run time):

    ./build.sh && ./build/run_tests.sh          # test_pipeline, test_analytic_grad, test_packed, test_views

Validation against the REAL Alkera Python (needs a venv with ray/tensordict/omegaconf/... and Alkera's src on the path;
validation-only pybind module that links torch_python):

    TORCH_PYTHON=<venv>/bin/python ./build_py.sh
    <venv>/bin/python tests/validate_rollout_corr_py.py     # IS/RS/metrics
    <venv>/bin/python tests/validate_losses_py.py           # loss values + autograd grads
    <venv>/bin/python tests/validate_advantage_py.py        # multi-trajectory advantage, curriculum, bypass batch helpers
    <venv>/bin/python tests/validate_analytic_grad_py.py    # analytic grads vs Python autograd

`tests/gen_pipeline_fixtures.py` regenerates the fixtures used by the pure-C++ `test_pipeline`
(`LBERL_REF_SRC=/path/to/alkera/src`). Packed layout: pass `AggLossOptions::cu_seqlens` (losses, analytic grads),
`verl_rollout_corr::PackedScope` (rollout correction) or the `cu_seqlens` argument (advantage); "seq-mean-token-sum-norm"
needs an explicit `loss_scale_factor` in the packed layout (there is no padded width).
