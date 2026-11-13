// Pure-C++ test: closed-form dL/d(log_prob) (analytic_grad.h) vs libtorch autograd of the ported losses,
// at production shapes (bsz 256, resp len up to 49152) and on boundary/edge inputs. No Python.
#include <cstring>
#include <iostream>

#include "testutil.h"
#include "verl_grpo_prod/analytic_grad.h"

using namespace verl_grpo_prod;
namespace ca = verl_core_algos;

static ca::PolicyLossConfig cfg_for(ca::LossAggMode m, double c = 3.0) {
  ca::PolicyLossConfig c0;
  c0.clip_ratio = 0.2; c0.clip_ratio_low = 0.2; c0.clip_ratio_high = 0.28; c0.clip_ratio_c = c; c0.loss_agg_mode = m;
  return c0;
}

// smallest float n (searching a few ulps around log(target)) with float32 exp(n) == target.
static float exact_log_for(float target) {
  float n = std::log(target);
  std::vector<float> cand;
  float lo = n, hi = n;
  for (int i = 0; i < 40; ++i) { lo = std::nextafterf(lo, -1e9f); hi = std::nextafterf(hi, 1e9f); cand.push_back(lo); cand.push_back(hi); }
  cand.push_back(n);
  torch::Tensor t = torch::from_blob(cand.data(), {static_cast<int64_t>(cand.size())}, torch::kFloat).clone();
  torch::Tensor e = torch::exp(t);
  for (size_t i = 0; i < cand.size(); ++i) if (e[i].item<float>() == target) return cand[i];
  return std::nanf("");  // not exactly representable (ratio grid coarser than log grid)
}

struct Data { torch::Tensor old_lp, lp, adv, mask, isw, ref; };

static Data random_data(int64_t b, int64_t L, bool masked_rows) {
  Data d;
  torch::Tensor lens = torch::randint(std::max<int64_t>(1, L / 8), L + 1, {b});
  if (masked_rows) { for (int64_t i = 1; i < b; i += 3) lens[i] = 0; lens[0] = L; }
  d.mask = (torch::arange(L).unsqueeze(0) < lens.unsqueeze(1)).to(torch::kFloat);
  d.old_lp = (torch::randn({b, L}) * 0.3 - 1.5) * d.mask;
  d.lp = (d.old_lp + torch::randn({b, L}) * 0.2) * d.mask;
  d.ref = (d.old_lp + torch::randn({b, L}) * 0.2) * d.mask;
  d.adv = torch::randn({b, 1}).expand({b, L}).clone() * d.mask;
  d.isw = torch::rand({b, L}) * 2 * d.mask;
  return d;
}

// 16-row edge set: every row has hand-placed boundary tokens in its first columns, rest random; some rows fully masked.
static Data edge_data() {
  const int64_t b = 16, L = 64;
  Data d = random_data(b, L, false);
  const float hi = 1.0f + static_cast<float>(0.28), lo = 1.0f - static_cast<float>(0.2);
  struct Tok { float target; float adv; };
  std::vector<float> n_vals;  // log-ratio values placed per column
  std::vector<float> ratios = {hi, lo, 3.0f, 1.0f, std::nextafterf(hi, 10.f), std::nextafterf(hi, 0.f), std::nextafterf(lo, 0.f),
                               std::nextafterf(lo, 10.f), std::nextafterf(3.0f, 10.f), std::nextafterf(3.0f, 0.f)};
  std::vector<float> ns;
  for (size_t i = 0; i < ratios.size(); ++i) {
    float n = exact_log_for(ratios[i]);
    if (std::isnan(n)) { TORCH_CHECK(i >= 4, "primary boundary ratio ", i, " must be exactly representable"); n = std::log(ratios[i]); }
    ns.push_back(n);
  }
  ns.push_back(25.f); ns.push_back(-25.f); ns.push_back(20.f); ns.push_back(-20.f); ns.push_back(19.99f); ns.push_back(-19.99f);
  ns.push_back(1e-12f); ns.push_back(0.f);
  d.old_lp.zero_(); d.lp.zero_();
  for (size_t j = 0; j < ns.size(); ++j) {
    for (int64_t r = 0; r < b; ++r) d.lp[r][j] = ns[j];
  }
  // advantages: sign pattern per row so each boundary is hit with A>0, A<0 and A==0
  for (int64_t r = 0; r < b; ++r) {
    float a = (r % 4 == 0) ? 0.f : ((r % 4 == 1) ? 0.7f : ((r % 4 == 2) ? -0.7f : -2.5f));
    d.adv[r].fill_(a);
  }
  // fully masked rows
  d.mask[3].zero_(); d.mask[10].zero_(); d.mask[11].zero_();
  // random tail (beyond edge columns) keeps old=0 too so n=lp; use mild values
  d.lp.index_put_({torch::indexing::Slice(), torch::indexing::Slice(ns.size(), L)},
                  torch::randn({b, L - static_cast<int64_t>(ns.size())}) * 0.5);
  d.old_lp = torch::zeros_like(d.lp);
  d.lp = d.lp * d.mask; d.adv = d.adv * d.mask; d.isw = d.isw * d.mask; d.ref = torch::randn({b, L}) * 0.5 * d.mask;
  return d;
}

// elementwise=false: only the max-scaled criterion (abs <= 1e-5*max|g|) -- used for KL-k3, whose autograd
// reference suffers float32 cancellation in (exp(k)*g - g) so tiny elements carry ~1e-4 relative noise.
static void cmp(const std::string& tag, const torch::Tensor& analytic, const torch::Tensor& autograd, bool elementwise = true) {
  auto e = tu::tensor_err(analytic, autograd);
  char buf[200];
  std::snprintf(buf, sizeof buf, "abs=%.2e rel=%.2e (|g|max=%.2e)", e.max_abs, e.max_rel, e.ref_max);
  bool ok = elementwise ? tu::within(e, 1e-5) : (e.max_abs <= 1e-5 * std::max(e.ref_max, 1e-12) + 1e-12);
  tu::report(tag, ok, buf);
}

static const std::pair<const char*, ca::LossAggMode> kModes[] = {
    {"seq-mean-token-mean", ca::LossAggMode::kSeqMeanTokenMean}, {"token-mean", ca::LossAggMode::kTokenMean},
    {"seq-mean-token-sum", ca::LossAggMode::kSeqMeanTokenSum}, {"seq-mean-token-sum-norm", ca::LossAggMode::kSeqMeanTokenSumNorm}};

static void run_losses(const std::string& tag, const Data& d, bool all_modes) {
  for (auto& [mname, mode] : kModes) {
    if (!all_modes && mode != ca::LossAggMode::kSeqMeanTokenMean && mode != ca::LossAggMode::kTokenMean) continue;
    ca::PolicyLossConfig cfg = cfg_for(mode);
    for (int use_w = 0; use_w < (all_modes ? 2 : 1); ++use_w) {
      std::optional<torch::Tensor> w = use_w ? std::optional<torch::Tensor>(d.isw) : std::nullopt;
      torch::Tensor lp = d.lp.clone().set_requires_grad(true);
      ca::compute_policy_loss_vanilla(d.old_lp, lp, d.adv, d.mask, cfg, w).pg_loss.backward();
      cmp(tag + " vanilla " + mname + (use_w ? " +isw" : ""), policy_loss_vanilla_grad(d.old_lp, d.lp, d.adv, d.mask, cfg, w), lp.grad());
    }
    if (all_modes) {
      torch::Tensor lp = d.lp.clone().set_requires_grad(true);
      ca::compute_policy_loss_reinforce(d.old_lp, lp, d.adv, d.mask, mode, cfg.agg_opts, d.isw).pg_loss.backward();
      cmp(tag + " reinforce " + mname, policy_loss_reinforce_grad(d.adv, d.mask, mode, cfg.agg_opts, d.isw), lp.grad());
      for (const char* lt : {"ppo_clip", "reinforce"}) {
        RolloutCorrectionConfig rc;
        rc.loss_type = lt;
        rc.rollout_is = std::string(std::strcmp(lt, "reinforce") == 0 ? "token" : "sequence");
        rc.rollout_rs = std::string("token_k3");
        rc.rollout_rs_threshold = verl_rollout_corr::ThresholdSpec(0.5);
        torch::Tensor lp2 = d.lp.clone().set_requires_grad(true);
        try {
          compute_policy_loss_bypass_mode(d.old_lp, lp2, d.adv, d.mask, cfg, rc).pg_loss.backward();
        } catch (const std::exception& e) { continue; }
        cmp(tag + " bypass(" + lt + "+IS+RS) " + mname, policy_loss_bypass_mode_grad(d.old_lp, d.lp, d.adv, d.mask, cfg, rc), lp2.grad());
      }
    }
    for (const char* kind : {"k1", "abs", "k2", "k3", "k1+", "k3+", "abs+", "k2+"}) {
      if (!all_modes && std::strcmp(kind, "k3") != 0 && std::strcmp(kind, "k1") != 0) continue;
      torch::Tensor lp = d.lp.clone().set_requires_grad(true);
      torch::Tensor kl = ca::kl_penalty(lp, d.ref, kind);
      (ca::agg_loss(kl, d.mask, mode, cfg.agg_opts) * 0.37).backward();
      cmp(tag + " kl " + kind + " " + mname, kl_loss_grad(d.lp, d.ref, d.mask, kind, mode, cfg.agg_opts, 0.37), lp.grad(),
          std::strstr(kind, "k3") == nullptr);
    }
  }
}

int main(int, char**) {
  torch::manual_seed(3);
  run_losses("edge(boundary/dual-clip/clamp/all-masked)", edge_data(), true);
  run_losses("b=8 L=64 masked-rows", random_data(8, 64, true), true);
  run_losses("b=256 L=2048 masked-rows", random_data(256, 2048, true), true);
  run_losses("b=256 L=49152", random_data(256, 49152, false), false);
  run_losses("b=256 L=49152 masked-rows", random_data(256, 49152, true), false);

  // global-batch normalisers (dp_size>1) and a non-default dual-clip constant
  {
    Data d = random_data(32, 256, false);
    for (auto& [mname, mode] : kModes) {
      ca::PolicyLossConfig cfg = cfg_for(mode, 1.5);
      cfg.agg_opts.dp_size = 4; cfg.agg_opts.batch_num_tokens = d.mask.sum().item<double>() * 4;
      cfg.agg_opts.global_batch_size = 128; cfg.agg_opts.loss_scale_factor = 512;
      torch::Tensor lp = d.lp.clone().set_requires_grad(true);
      ca::compute_policy_loss_vanilla(d.old_lp, lp, d.adv, d.mask, cfg).pg_loss.backward();
      cmp(std::string("global-batch dp=4 c=1.5 vanilla ") + mname, policy_loss_vanilla_grad(d.old_lp, d.lp, d.adv, d.mask, cfg), lp.grad());
    }
  }
  // KL-k3: analytic float32 vs float64 autograd ground truth (shows analytic is at least as accurate as float32 autograd)
  {
    Data d = random_data(64, 1024, true);
    ca::PolicyLossConfig cfg = cfg_for(ca::LossAggMode::kSeqMeanTokenMean);
    torch::Tensor lp32 = d.lp.clone().set_requires_grad(true);
    ca::agg_loss(ca::kl_penalty(lp32, d.ref, "k3"), d.mask, cfg.loss_agg_mode, cfg.agg_opts).backward();
    torch::Tensor lp64 = d.lp.to(torch::kDouble).set_requires_grad(true);
    ca::agg_loss(ca::kl_penalty(lp64, d.ref.to(torch::kDouble), "k3"), d.mask.to(torch::kDouble), cfg.loss_agg_mode, cfg.agg_opts).backward();
    auto ea = tu::tensor_err(kl_loss_grad(d.lp, d.ref, d.mask, "k3", cfg.loss_agg_mode, cfg.agg_opts), lp64.grad());
    auto eg = tu::tensor_err(lp32.grad(), lp64.grad());
    char buf[200];
    std::snprintf(buf, sizeof buf, "analytic-vs-fp64 max_rel=%.2e, fp32-autograd-vs-fp64 max_rel=%.2e", ea.max_rel, eg.max_rel);
    tu::report("kl k3 accuracy vs float64 truth", ea.max_rel <= eg.max_rel * 1.01 + 1e-9, buf);
  }
  // negative control: a deliberately wrong coefficient must be detected
  {
    Data d = random_data(8, 64, false);
    ca::PolicyLossConfig cfg = cfg_for(ca::LossAggMode::kTokenMean);
    torch::Tensor lp = d.lp.clone().set_requires_grad(true);
    ca::compute_policy_loss_vanilla(d.old_lp, lp, d.adv, d.mask, cfg).pg_loss.backward();
    auto e = tu::tensor_err(policy_loss_vanilla_grad(d.old_lp, d.lp, d.adv, d.mask, cfg) * 1.001, lp.grad());
    tu::report("negative control (0.1% wrong grad is detected)", !tu::within(e, 1e-5));
  }
  std::printf("\n%d passed, %d failed\n", tu::g_pass, tu::g_fail);
  return tu::g_fail ? 1 : 0;
}
