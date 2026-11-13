// Pure-C++ end-to-end test: advantage stage -> apply_bypass_mode -> bypass loss -> autograd,
// run on fixtures produced once from the real Alkera Python. NO Python at run time; links libtorch only.
// Usage: test_pipeline <fixtures_dir>
#include <iostream>
#include <optional>

#include "testutil.h"
#include "verl_data_proto/tensor_batch.h"
#include "verl_grpo_prod/advantage.h"
#include "verl_grpo_prod/bypass_mode.h"

using namespace verl_grpo_prod;

static std::optional<std::string> opt_str(const std::string& v) {
  return v == "none" ? std::nullopt : std::optional<std::string>(v);
}
static std::optional<verl_rollout_corr::ThresholdSpec> opt_spec(const std::string& v) {
  if (v == "none") return std::nullopt;
  char* end = nullptr;
  double x = std::strtod(v.c_str(), &end);
  if (end && *end == '\0') return verl_rollout_corr::ThresholdSpec(x);
  return verl_rollout_corr::ThresholdSpec(v);
}

static void run_scenario(const std::string& dir, const std::string& name) {
  tu::Fixture f = tu::read_fixture(dir + "/pipeline_" + name + ".txt");
  const int steps = std::stoi(f.c["steps"]);
  CurriculumState state;
  torch::Tensor adv, ret, mask;
  for (int s = 0; s < steps; ++s) {
    const std::string k = std::to_string(s);
    AdvantageStageInputs in;
    in.rm_scores = f.t["rm_scores_" + k];
    in.response_mask = f.t["response_mask_" + k];
    mask = in.response_mask;
    in.uid = f.s["uid_" + k];
    in.batch_keys = f.s["keys_" + k];
    if (f.t.count("process_adv_" + k)) in.process_advantages = f.t["process_adv_" + k];
    if (std::stoi(f.c["curriculum"])) {
      CurriculumConfig cc;
      cc.ema_decay = std::stod(f.c["cur_ema_decay"]);
      cc.min_observations = std::stoll(f.c["cur_min_observations"]);
      cc.lower_success_rate = std::stod(f.c["cur_lower_success_rate"]);
      cc.upper_success_rate = std::stod(f.c["cur_upper_success_rate"]);
      cc.inactive_weight = std::stod(f.c["cur_inactive_weight"]);
      in.curriculum = cc;
      in.curriculum_task_ids = f.s["task_ids_" + k];
      in.curriculum_static_weights = f.d["static_weights_" + k];
      in.curriculum_base_reward_scores = f.d["base_" + k];
    }
    AdvantageStageResult r = compute_advantage_stage(in, state);
    auto ea = tu::tensor_err(r.advantages, f.t["adv_" + k]);
    auto er = tu::tensor_err(r.returns, f.t["ret_" + k]);
    double mrel = 0;
    bool keys_ok = r.metrics.size() == f.m["advmetrics_" + k].size();
    for (auto& kv : f.m["advmetrics_" + k]) {
      auto it = r.metrics.find(kv.first);
      if (it == r.metrics.end()) { keys_ok = false; continue; }
      mrel = std::max(mrel, tu::rel(it->second, kv.second));
    }
    char buf[200];
    std::snprintf(buf, sizeof buf, "adv_abs=%.2e ret_abs=%.2e metrics_rel=%.2e", ea.max_abs, er.max_abs, mrel);
    tu::report(name + " advantage step " + k, tu::within(ea, 1e-5) && tu::within(er, 1e-5) && mrel <= 1e-5 && keys_ok, buf);
    adv = r.advantages;
  }

  // ---- bypass loss with libtorch autograd on the fixture's log-probs
  torch::Tensor rollout_lp = f.t["rollout_lp"];
  torch::Tensor lp = f.t["cur_lp"].clone().set_requires_grad(true);
  verl_data_proto::TensorBatch batch =
      verl_data_proto::TensorBatch::from_dict({{"rollout_log_probs", rollout_lp}, {"response_mask", mask}});
  RolloutCorrectionConfig rc;
  rc.bypass_mode = true;
  rc.loss_type = f.c["loss_type"];
  rc.rollout_is = opt_str(f.c["rollout_is"]);
  rc.rollout_is_threshold = opt_spec(f.c["rollout_is_threshold"]);
  rc.rollout_rs = opt_str(f.c["rollout_rs"]);
  rc.rollout_rs_threshold = opt_spec(f.c["rollout_rs_threshold"]);
  BypassModeSetup setup = apply_bypass_mode(batch, rc);
  tu::report(name + " apply_bypass_mode", setup.loss_mode == "bypass_mode" &&
                 torch::equal(batch.at("old_log_probs"), rollout_lp));

  verl_core_algos::PolicyLossConfig cfg;
  cfg.clip_ratio = 0.2;
  cfg.clip_ratio_low = std::stod(f.c["clip_low"]);
  cfg.clip_ratio_high = std::stod(f.c["clip_high"]);
  cfg.clip_ratio_c = std::stod(f.c["clip_c"]);
  cfg.loss_agg_mode = verl_core_algos::parse_loss_agg_mode(f.c["agg"]);
  BypassLossResult lr = compute_policy_loss_bypass_mode(batch.at("old_log_probs"), lp, adv, mask, cfg, rc);
  lr.pg_loss.backward();
  const double loss_ref = f.d["loss"][0];
  auto eg = tu::tensor_err(lp.grad(), f.t["grad"]);
  double mrel = 0;
  bool keys_ok = lr.metrics.size() == f.m["lossmetrics"].size();
  for (auto& kv : f.m["lossmetrics"]) {
    auto it = lr.metrics.find(kv.first);
    if (it == lr.metrics.end()) { keys_ok = false; continue; }
    mrel = std::max(mrel, tu::rel(it->second, kv.second));
  }
  char buf[240];
  std::snprintf(buf, sizeof buf, "loss=%.8g ref=%.8g rel=%.2e | grad abs=%.2e rel=%.2e | metrics(%zu) rel=%.2e",
                lr.pg_loss.item<double>(), loss_ref, tu::rel(lr.pg_loss.item<double>(), loss_ref), eg.max_abs,
                eg.max_rel, lr.metrics.size(), mrel);
  tu::report(name + " bypass loss+grad (libtorch autograd vs Python fixture)",
             tu::rel(lr.pg_loss.item<double>(), loss_ref) <= 1e-5 && tu::within(eg, 1e-5) && mrel <= 1e-5 && keys_ok, buf);
}

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "tests/fixtures";
  for (const char* n : {"prod_bypass_ppoclip", "curriculum_3steps_ema", "reinforce_is_rs", "edge_constant_rewards_masked"}) {
    try {
      run_scenario(dir, n);
    } catch (const std::exception& e) {
      tu::report(n, false, e.what());
    }
  }
  std::printf("\n%d passed, %d failed\n", tu::g_pass, tu::g_fail);
  return tu::g_fail ? 1 : 0;
}
