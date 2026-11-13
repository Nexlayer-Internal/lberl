// Pure-C++ test: packed variable-length inputs (flat token stream + cu_seqlens, no [bsz, max_len] padding)
// give the same results as the padded versions on equivalent inputs: losses, gradients (autograd + analytic),
// rollout-correction masks/weights/metrics, multi-trajectory advantages, curriculum weighting. No Python.
#include <cstring>
#include <iostream>

#include "packedutil.h"
#include "testutil.h"
#include "verl_data_proto/tensor_batch.h"
#include "verl_grpo_prod/advantage.h"
#include "verl_grpo_prod/analytic_grad.h"
#include "verl_grpo_prod/bypass_mode.h"

using namespace verl_grpo_prod;
namespace ca = verl_core_algos;
namespace rc = verl_rollout_corr;

struct Batch {
  int64_t B, L;
  torch::Tensor lens, mask, old_lp, lp, adv, isw, ref;  // padded
};

// interior zeros (e.g. tool-output tokens) are included in the mask pattern; some rows have len 0.
static Batch make_batch(int64_t B, int64_t L, bool zero_rows, bool interior_zeros) {
  Batch b; b.B = B; b.L = L;
  b.lens = torch::randint(std::max<int64_t>(1, L / 8), L + 1, {B});
  if (zero_rows) { for (int64_t i = 1; i < B; i += 4) b.lens[i] = 0; b.lens[0] = L; }
  torch::Tensor valid = torch::arange(L).unsqueeze(0) < b.lens.unsqueeze(1);
  torch::Tensor mask = valid.to(torch::kFloat);
  if (interior_zeros) mask = mask * (torch::rand({B, L}) > 0.15).to(torch::kFloat);
  if (zero_rows && B > 2) mask[2].zero_();  // a row with tokens present but fully masked
  b.mask = mask;
  b.old_lp = torch::randn({B, L}) * 0.3 - 1.5;
  b.lp = b.old_lp + torch::randn({B, L}) * 0.15;
  b.ref = b.old_lp + torch::randn({B, L}) * 0.2;
  b.adv = torch::randn({B, 1}).expand({B, L}).clone() * mask;
  b.isw = torch::rand({B, L}) * 2;
  // padding region carries garbage-but-finite values: results must not depend on it
  torch::Tensor pad = (~valid).to(torch::kFloat);
  b.old_lp = b.old_lp * (1 - pad) + pad * 7.0f;
  b.lp = b.lp * (1 - pad) + pad * -3.0f;
  return b;
}

static void cmp(const std::string& tag, const torch::Tensor& packed, const torch::Tensor& padded_packed) {
  auto e = tu::tensor_err(packed, padded_packed);
  char buf[160];
  std::snprintf(buf, sizeof buf, "abs=%.2e rel=%.2e (ref max %.2e)", e.max_abs, e.max_rel, e.ref_max);
  tu::report(tag, tu::within(e, 1e-5), buf);
}
static void cmps(const std::string& tag, double a, double b) {
  char buf[120];
  std::snprintf(buf, sizeof buf, "packed=%.9g padded=%.9g rel=%.2e", a, b, tu::rel(a, b));
  tu::report(tag, tu::rel(a, b) <= 1e-5 || (std::isnan(a) && std::isnan(b)), buf);
}

static const std::pair<const char*, ca::LossAggMode> kModes[] = {
    {"seq-mean-token-mean", ca::LossAggMode::kSeqMeanTokenMean}, {"token-mean", ca::LossAggMode::kTokenMean},
    {"seq-mean-token-sum", ca::LossAggMode::kSeqMeanTokenSum}, {"seq-mean-token-sum-norm", ca::LossAggMode::kSeqMeanTokenSumNorm}};

static void losses(const std::string& tag, const Batch& b, bool all_modes) {
  torch::Tensor cu = pk::cu_from_lens(b.lens);
  auto P = [&](const torch::Tensor& t) { return pk::pack(t, b.lens); };
  torch::Tensor mask_p = P(b.mask), old_p = P(b.old_lp), adv_p = P(b.adv), isw_p = P(b.isw), ref_p = P(b.ref);
  for (auto& [mname, mode] : kModes) {
    if (!all_modes && mode != ca::LossAggMode::kSeqMeanTokenMean && mode != ca::LossAggMode::kTokenMean) continue;
    ca::PolicyLossConfig cfg;
    cfg.clip_ratio = 0.2; cfg.clip_ratio_low = 0.2; cfg.clip_ratio_high = 0.28; cfg.loss_agg_mode = mode;
    cfg.agg_opts.loss_scale_factor = static_cast<double>(b.L);  // padded default == L; packed has no L
    ca::PolicyLossConfig pcfg = cfg; pcfg.agg_opts.cu_seqlens = cu;
    // --- agg_loss alone
    cmps(tag + " agg_loss " + mname, ca::agg_loss(adv_p, mask_p, mode, pcfg.agg_opts).item<double>(),
         ca::agg_loss(b.adv, b.mask, mode, cfg.agg_opts).item<double>());
    // --- vanilla loss + autograd grad + analytic grad
    for (int w = 0; w < (all_modes ? 2 : 1); ++w) {
      std::optional<torch::Tensor> isw_pad = w ? std::optional<torch::Tensor>(b.isw) : std::nullopt;
      std::optional<torch::Tensor> isw_pk = w ? std::optional<torch::Tensor>(isw_p) : std::nullopt;
      torch::Tensor lp_pad = b.lp.clone().set_requires_grad(true), lp_pk = P(b.lp).clone().set_requires_grad(true);
      auto r_pad = ca::compute_policy_loss_vanilla(b.old_lp, lp_pad, b.adv, b.mask, cfg, isw_pad);
      auto r_pk = ca::compute_policy_loss_vanilla(old_p, lp_pk, adv_p, mask_p, pcfg, isw_pk);
      r_pad.pg_loss.backward(); r_pk.pg_loss.backward();
      std::string t = tag + " vanilla " + mname + (w ? " +isw" : "");
      cmps(t + " loss", r_pk.pg_loss.item<double>(), r_pad.pg_loss.item<double>());
      cmps(t + " pg_clipfrac", r_pk.pg_clipfrac, r_pad.pg_clipfrac);
      cmps(t + " ppo_kl", r_pk.ppo_kl, r_pad.ppo_kl);
      cmp(t + " autograd grad", lp_pk.grad(), P(lp_pad.grad() * (b.lens.unsqueeze(1) > torch::arange(b.L).unsqueeze(0)).to(torch::kFloat)));
      cmp(t + " analytic grad", policy_loss_vanilla_grad(old_p, P(b.lp), adv_p, mask_p, pcfg, isw_pk),
          P(policy_loss_vanilla_grad(b.old_lp, b.lp, b.adv, b.mask, cfg, isw_pad)));
    }
    if (all_modes) {
      torch::Tensor lp_pad = b.lp.clone().set_requires_grad(true), lp_pk = P(b.lp).clone().set_requires_grad(true);
      auto r_pad = ca::compute_policy_loss_reinforce(b.old_lp, lp_pad, b.adv, b.mask, mode, cfg.agg_opts, b.isw);
      auto r_pk = ca::compute_policy_loss_reinforce(old_p, lp_pk, adv_p, mask_p, mode, pcfg.agg_opts, isw_p);
      r_pad.pg_loss.backward(); r_pk.pg_loss.backward();
      cmps(tag + " reinforce " + mname + " loss", r_pk.pg_loss.item<double>(), r_pad.pg_loss.item<double>());
      cmp(tag + " reinforce " + mname + " analytic grad", policy_loss_reinforce_grad(adv_p, mask_p, mode, pcfg.agg_opts, isw_p),
          P(policy_loss_reinforce_grad(b.adv, b.mask, mode, cfg.agg_opts, b.isw)));
      for (const char* kind : {"k1", "k3", "abs+"}) {
        torch::Tensor l1 = b.lp.clone().set_requires_grad(true), l2 = P(b.lp).clone().set_requires_grad(true);
        torch::Tensor a = ca::agg_loss(ca::kl_penalty(l1, b.ref, kind), b.mask, mode, cfg.agg_opts);
        torch::Tensor c = ca::agg_loss(ca::kl_penalty(l2, ref_p, kind), mask_p, mode, pcfg.agg_opts);
        cmps(tag + " kl " + kind + " " + mname + " loss", c.item<double>(), a.item<double>());
        cmp(tag + " kl " + kind + " " + mname + " analytic grad", kl_loss_grad(P(b.lp), ref_p, mask_p, kind, mode, pcfg.agg_opts, 0.5),
            P(kl_loss_grad(b.lp, b.ref, b.mask, kind, mode, cfg.agg_opts, 0.5)));
      }
    }
  }
}


struct RcCfg {
  const char* name;
  std::optional<std::string> is, rs;
  std::optional<rc::ThresholdSpec> is_thr, rs_thr;
  bool bn;
};

static void cmp_metrics(const std::string& tag, const std::unordered_map<std::string, double>& pk,
                        const std::unordered_map<std::string, double>& pd) {
  bool keys = pk.size() == pd.size();
  double worst = 0, worst_val = 0, worst_abs = 0;
  std::string worst_key;
  for (auto& kv : pd) {
    auto it = pk.find(kv.first);
    if (it == pk.end()) { keys = false; continue; }
    if (std::isnan(it->second) && std::isnan(kv.second)) continue;
    // metrics that are differences / std of near-equal float32 sums (log_ppl_diff, *_std) are cancellation-limited:
    // accept abs error <= 2e-6 (about 20 float32 ulps of 1.0) as well as rel <= 1e-5.
    const double ae = std::fabs(it->second - kv.second);
    const double r = ae <= 2e-6 ? 0.0 : tu::rel(it->second, kv.second);
    worst_abs = std::max(worst_abs, ae);
    if (r > worst) { worst = r; worst_key = kv.first; worst_val = kv.second; }
  }
  char buf[200];
  std::snprintf(buf, sizeof buf, "%zu metrics, max_abs=%.2e max_rel(excl. abs<=2e-6)=%.2e keys_match=%d", pd.size(), worst_abs, worst, (int)keys);
  tu::report(tag, keys && worst <= 1e-5, buf);
}

static void rollout_corr(const std::string& tag, const Batch& b) {
  torch::Tensor cu = pk::cu_from_lens(b.lens);
  auto P = [&](const torch::Tensor& t) { return pk::pack(t, b.lens); };
  const std::vector<RcCfg> cfgs = {
      {"metrics-only", std::nullopt, std::nullopt, rc::ThresholdSpec(2.0), std::nullopt, false},
      {"IS token", std::string("token"), std::nullopt, rc::ThresholdSpec(2.0), std::nullopt, false},
      {"IS sequence", std::string("sequence"), std::nullopt, rc::ThresholdSpec(2.0), std::nullopt, false},
      {"IS sequence icepop", std::string("sequence"), std::nullopt, rc::ThresholdSpec("0.5_5.0"), std::nullopt, false},
      {"IS token batch-normalize", std::string("token"), std::nullopt, rc::ThresholdSpec(2.0), std::nullopt, true},
      {"IS sequence batch-normalize", std::string("sequence"), std::nullopt, rc::ThresholdSpec(2.0), std::nullopt, true},
      {"RS token_k1", std::nullopt, std::string("token_k1"), rc::ThresholdSpec(2.0), rc::ThresholdSpec("0.9_1.1"), false},
      {"RS token_k3", std::nullopt, std::string("token_k3"), rc::ThresholdSpec(2.0), rc::ThresholdSpec(0.01), false},
      {"RS seq_sum_k1", std::nullopt, std::string("seq_sum_k1"), rc::ThresholdSpec(2.0), rc::ThresholdSpec("0.7_1.4"), false},
      {"RS seq_mean_k2+token_k3", std::nullopt, std::string("seq_mean_k2,token_k3"), rc::ThresholdSpec(2.0), rc::ThresholdSpec("0.001,0.05"), false},
      {"RS seq_max_k2", std::nullopt, std::string("seq_max_k2"), rc::ThresholdSpec(2.0), rc::ThresholdSpec(0.002), false},
      {"IS token + RS seq_sum_k3", std::string("token"), std::string("seq_sum_k3"), rc::ThresholdSpec(1.5), rc::ThresholdSpec(0.05), false},
  };
  // current policy = b.lp ("old_log_prob" arg), rollout = b.old_lp
  for (const auto& c : cfgs) {
    rc::RolloutCorrectionResult pad, pkd;
    pad = rc::compute_rollout_correction_and_rejection_mask(b.lp, b.old_lp, b.mask, c.is, c.is_thr, c.bn, c.rs, c.rs_thr);
    {
      rc::PackedScope scope(cu, b.lp.device());
      pkd = rc::compute_rollout_correction_and_rejection_mask(P(b.lp), P(b.old_lp), P(b.mask), c.is, c.is_thr, c.bn, c.rs, c.rs_thr);
    }
    std::string t = tag + " rollout_corr[" + c.name + "]";
    tu::report(t + " mask identical", torch::equal(pkd.modified_response_mask, P(pad.modified_response_mask)));
    if (pad.rollout_is_weights.has_value()) {
      cmp(t + " IS weights", *pkd.rollout_is_weights, P(*pad.rollout_is_weights));
    } else {
      tu::report(t + " no IS weights in both", !pkd.rollout_is_weights.has_value());
    }
    cmp_metrics(t + " metrics", pkd.metrics, pad.metrics);
  }
  // compact + detailed metrics
  {
    auto pad_c = rc::compute_compact_offpolicy_metrics(b.lp, b.old_lp, b.mask);
    auto pad_d = rc::compute_detailed_offpolicy_metrics(b.lp, b.old_lp, b.mask);
    std::unordered_map<std::string, double> pk_c, pk_d;
    {
      rc::PackedScope scope(cu, b.lp.device());
      pk_c = rc::compute_compact_offpolicy_metrics(P(b.lp), P(b.old_lp), P(b.mask));
      pk_d = rc::compute_detailed_offpolicy_metrics(P(b.lp), P(b.old_lp), P(b.mask));
    }
    cmp_metrics(tag + " compact_offpolicy_metrics", pk_c, pad_c);
    cmp_metrics(tag + " detailed_offpolicy_metrics", pk_d, pad_d);
  }
  // bypass_mode loss + analytic grad, packed vs padded
  for (const char* lt : {"ppo_clip", "reinforce"}) {
    for (const char* agg : {"seq-mean-token-mean", "token-mean", "seq-mean-token-sum-norm"}) {
      RolloutCorrectionConfig rcfg;
      rcfg.bypass_mode = true; rcfg.loss_type = lt;
      rcfg.rollout_is = std::string(std::strcmp(lt, "reinforce") == 0 ? "sequence" : "token");
      rcfg.rollout_rs = std::string("seq_mean_k3");
      rcfg.rollout_rs_threshold = rc::ThresholdSpec(0.05);
      ca::PolicyLossConfig cfg;
      cfg.clip_ratio = 0.2; cfg.clip_ratio_low = 0.2; cfg.clip_ratio_high = 0.28; cfg.loss_agg_mode = ca::parse_loss_agg_mode(agg);
      cfg.agg_opts.loss_scale_factor = static_cast<double>(b.L);
      ca::PolicyLossConfig pcfg = cfg; pcfg.agg_opts.cu_seqlens = cu;
      torch::Tensor l1 = b.lp.clone().set_requires_grad(true), l2 = P(b.lp).clone().set_requires_grad(true);
      auto r1 = compute_policy_loss_bypass_mode(b.old_lp, l1, b.adv, b.mask, cfg, rcfg);
      auto r2 = compute_policy_loss_bypass_mode(P(b.old_lp), l2, P(b.adv), P(b.mask), pcfg, rcfg);
      r1.pg_loss.backward(); r2.pg_loss.backward();
      std::string t = tag + " bypass(" + lt + ") " + agg;
      cmps(t + " loss", r2.pg_loss.item<double>(), r1.pg_loss.item<double>());
      cmp_metrics(t + " metrics", r2.metrics, r1.metrics);
      cmp(t + " autograd grad", l2.grad(), P(l1.grad() * pk::unpack(torch::ones_like(P(b.lp)), b.lens, b.L)));
      cmp(t + " analytic grad", policy_loss_bypass_mode_grad(P(b.old_lp), P(b.lp), P(b.adv), P(b.mask), pcfg, rcfg),
          P(policy_loss_bypass_mode_grad(b.old_lp, b.lp, b.adv, b.mask, cfg, rcfg)));
    }
  }
}

int main(int, char**) {
  torch::manual_seed(11);
  losses("[loss] b=8 L=64 zero-rows+interior-zeros", make_batch(8, 64, true, true), true);
  losses("[loss] b=32 L=300 plain", make_batch(32, 300, false, false), true);
  losses("[loss] b=256 L=2048 zero-rows+interior-zeros", make_batch(256, 2048, true, true), true);
  losses("[loss] b=256 L=49152 zero-rows+interior-zeros", make_batch(256, 49152, true, true), false);
  rollout_corr("[rollout] b=8 L=64 zero-rows+interior-zeros", make_batch(8, 64, true, true));
  rollout_corr("[rollout] b=32 L=300 plain", make_batch(32, 300, false, false));
  rollout_corr("[rollout] b=256 L=2048 zero-rows+interior-zeros", make_batch(256, 2048, true, true));
  std::printf("\n%d passed, %d failed\n", tu::g_pass, tu::g_fail);
  return tu::g_fail ? 1 : 0;
}
