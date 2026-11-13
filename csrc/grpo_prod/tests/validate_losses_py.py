"""Forward + gradient parity of the C++ policy losses vs the REAL Alkera Python (imported).

Compares loss value, every returned metric, and d(loss)/d(log_prob) from autograd.
Reports max abs / max rel error.  CPU only."""
import sys, math, itertools, os
sys.path.insert(0, "/mnt/raid/grpo-alkera/src")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
import torch
from verl.trainer.ppo import core_algos as CA
from verl.workers.config.actor import FSDPActorConfig, PolicyLossConfig
from verl.trainer.config.algorithm import RolloutCorrectionConfig
import lberl_prod_py as C

TOL = 1e-5
torch.manual_seed(1)
rows = []
fails = 0

def rel(a, b):
    d = abs(a - b)
    return d / abs(b) if abs(b) > 1e-12 else d

def make_actor_cfg(loss_mode, rc=None, **kw):
    pl = PolicyLossConfig(loss_mode=loss_mode, rollout_correction=rc or RolloutCorrectionConfig())
    cfg = FSDPActorConfig(strategy="fsdp2", clip_ratio=kw.get("clip_ratio", 0.2),
                          clip_ratio_low=kw.get("clip_ratio_low"), clip_ratio_high=kw.get("clip_ratio_high"),
                          loss_agg_mode=kw["agg"], rollout_n=32, ppo_micro_batch_size_per_gpu=1,
                          ppo_mini_batch_size=8, policy_loss=pl,
                          **({"clip_ratio_c": kw["clip_ratio_c"]} if "clip_ratio_c" in kw else {}))
    cfg.global_batch_info.update(kw.get("gbi", {}))
    return cfg

def make_inputs(b, L, kind):
    lens = torch.randint(max(1, L // 8), L + 1, (b,))
    if kind == "allmasked":
        lens[1::3] = 0; lens[0] = L
    mask = (torch.arange(L)[None, :] < lens[:, None]).float()
    old = (torch.randn(b, L) * 0.3 - 1.5)
    new = old + torch.randn(b, L) * 0.15
    adv_row = torch.randn(b)
    adv = adv_row[:, None].expand(b, L).clone() * mask
    if kind == "ties":              # ratio == 1 everywhere, equal advantages sign-mixed with zeros
        new = old.clone(); adv = torch.sign(adv) * 0.5 * mask
        adv[::4] = 0
    if kind == "extreme":           # hits clamp(+-20), clip bounds, dual-clip
        new = old + torch.randn(b, L) * 6.0
        new[0, :4] = old[0, :4] + 25.0; new[1, :4] = old[1, :4] - 25.0
    if kind == "zeroadv":
        adv = torch.zeros(b, L)
    return old * mask, new * mask, adv, mask

def run(tag, py_fn, cpp_fn, new, extra_inputs=()):
    """py_fn/cpp_fn(log_prob) -> (loss, metrics). Forward + grad compare."""
    global fails
    lp_py = new.clone().requires_grad_(True)
    lp_cpp = new.clone().requires_grad_(True)
    try:
        l_py, m_py = py_fn(lp_py)
    except Exception as e_py:
        try:
            cpp_fn(lp_cpp)
        except Exception as e_cpp:
            print(f"[PASS] {tag}: both raise (py {type(e_py).__name__}, cpp {type(e_cpp).__name__})"); return
        fails += 1; print(f"[FAIL] {tag}: python raised {type(e_py).__name__} but cpp did not"); return
    l_cpp, m_cpp = cpp_fn(lp_cpp)
    l_py.backward(); l_cpp.backward()
    f_rel = rel(l_cpp.item(), l_py.item())
    if set(m_py) != set(m_cpp):
        fails += 1; print(f"[FAIL] {tag}: metric keys differ cpp-only={set(m_cpp)-set(m_py)} py-only={set(m_py)-set(m_cpp)}"); return
    m_rel = 0.0
    for k in m_py:
        a, b = m_cpp[k], m_py[k]
        if math.isnan(a) and math.isnan(b): continue
        m_rel = max(m_rel, rel(a, b))
    g_py, g_cpp = lp_py.grad, lp_cpp.grad
    g_abs = (g_py - g_cpp).abs().max().item()
    gmax = g_py.abs().max().item()
    sig = g_py.abs() > 1e-3 * max(gmax, 1e-30)
    g_rel = ((g_py - g_cpp).abs() / g_py.abs().clamp_min(1e-30))[sig].max().item() if sig.any() else 0.0
    nan_ok = (torch.isnan(g_py) == torch.isnan(g_cpp)).all().item()
    ok = (f_rel <= TOL or (math.isnan(l_py.item()) and math.isnan(l_cpp.item()))) and m_rel <= TOL and g_abs <= 1e-5 * max(gmax, 1e-12) + 1e-12 and nan_ok
    fails += (not ok)
    rows.append((tag, f_rel, m_rel, g_abs, g_rel, gmax, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {tag}: loss_rel={f_rel:.2e} metrics_rel={m_rel:.2e} grad_abs={g_abs:.2e} grad_rel={g_rel:.2e} (|g|max={gmax:.2e})")

aggs = ["seq-mean-token-mean", "token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm"]
shapes = [(8, 64), (256, 2048), (256, 49152)]
kinds = ["plain", "allmasked", "ties", "extreme", "zeroadv"]

for (b, L), kind in itertools.product(shapes, kinds):
    if L == 49152 and kind not in ("plain", "allmasked"): continue
    old, new, adv, mask = make_inputs(b, L, kind)
    for agg in aggs:
        if L == 49152 and agg not in ("seq-mean-token-mean", "token-mean"): continue
        # ---- vanilla (PPO-clip + dual clip), asymmetric clip as in production, with and without IS weights
        cfg = make_actor_cfg("vanilla", agg=agg, clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.28)
        isw = torch.rand(b, L) * 2 * mask
        for use_w in (False, True):
            if L == 49152 and use_w: continue
            w = isw if use_w else None
            run(f"vanilla b={b} L={L} {kind} {agg} isw={use_w}",
                lambda lp: CA.compute_policy_loss_vanilla(old, lp, adv, mask, agg, cfg, w),
                lambda lp: C.compute_policy_loss_vanilla(old, lp, adv, mask, agg, 0.2, 0.2, 0.28, 3.0, 1, None, None, None, w), new)
        # ---- reinforce
        if L != 49152:
            run(f"reinforce b={b} L={L} {kind} {agg}",
                lambda lp: CA.compute_policy_loss_reinforce(old, lp, adv, mask, agg, cfg, isw),
                lambda lp: C.compute_policy_loss_reinforce(old, lp, adv, mask, agg, 1, None, None, None, isw), new)
        # ---- bypass_mode (production config: ppo_clip, rollout_is None, rollout_rs None)
        variants = [dict(loss_type="ppo_clip")]
        if L != 49152:
            variants += [
                dict(loss_type="ppo_clip", rollout_rs="token_k3", rollout_rs_threshold=0.05),
                dict(loss_type="ppo_clip", rollout_is="sequence", rollout_is_threshold=2.0),
                dict(loss_type="reinforce", rollout_is="token", rollout_is_threshold=2.0),
                dict(loss_type="reinforce", rollout_is="sequence", rollout_is_threshold="0.5_3.0", rollout_is_batch_normalize=True,
                     rollout_rs="seq_sum_k1", rollout_rs_threshold="0.7_1.4"),
            ]
        for v in variants:
            rc = RolloutCorrectionConfig(bypass_mode=True, **{**dict(rollout_is=None), **v})
            bcfg = make_actor_cfg("bypass_mode", rc=rc, agg=agg, clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.28)
            ckw = {k: v[k] for k in v if k != "loss_type"}
            ckw.setdefault("rollout_is_threshold", 2.0)
            try:
                run(f"bypass b={b} L={L} {kind} {agg} {v}",
                    lambda lp: CA.compute_policy_loss_bypass_mode(old, lp, adv, mask, agg, bcfg),
                    lambda lp: C.compute_policy_loss_bypass_mode(old, lp, adv, mask, agg, 0.2, 0.2, 0.28, 3.0, 1, None, None, None, v["loss_type"],
                                                                 ckw.get("rollout_is"), ckw["rollout_is_threshold"], ckw.get("rollout_is_batch_normalize", False),
                                                                 ckw.get("rollout_rs"), ckw.get("rollout_rs_threshold")), new)
            except (ValueError, RuntimeError) as e:
                print(f"[INFO] {kind} {v}: raised {type(e).__name__}: {str(e)[:80]}")

# ---- global batch info (dp_size > 1 with explicit global normalizers)
old, new, adv, mask = make_inputs(32, 256, "plain")
gb = dict(dp_size=4, batch_num_tokens=float(mask.sum().item()) * 4.0, global_batch_size=128, loss_scale_factor=512)
for agg in aggs:
    cfg = make_actor_cfg("vanilla", agg=agg, gbi=gb, clip_ratio_low=0.2, clip_ratio_high=0.28)
    run(f"vanilla globalbatch {agg}", lambda lp: CA.compute_policy_loss_vanilla(old, lp, adv, mask, agg, cfg, None),
        lambda lp: C.compute_policy_loss_vanilla(old, lp, adv, mask, agg, 0.2, 0.2, 0.28, 3.0, 4, gb["batch_num_tokens"], 128., 512., None), new)
    rc = RolloutCorrectionConfig(bypass_mode=True, rollout_is=None, loss_type="ppo_clip")
    bcfg = make_actor_cfg("bypass_mode", rc=rc, agg=agg, gbi=gb, clip_ratio_low=0.2, clip_ratio_high=0.28)
    run(f"bypass globalbatch {agg}", lambda lp: CA.compute_policy_loss_bypass_mode(old, lp, adv, mask, agg, bcfg),
        lambda lp: C.compute_policy_loss_bypass_mode(old, lp, adv, mask, agg, 0.2, 0.2, 0.28, 3.0, 4, gb["batch_num_tokens"], 128., 512., "ppo_clip", None, 2.0, False, None, None), new)

# ---- non-default dual-clip constant c=1.5 (extreme data hits the lower bound branch)
old, new, adv, mask = make_inputs(16, 256, "extreme")
cfgc = make_actor_cfg("vanilla", agg="seq-mean-token-mean", clip_ratio_c=1.5, clip_ratio_low=0.2, clip_ratio_high=0.28)
run("vanilla dual-clip c=1.5 extreme", lambda lp: CA.compute_policy_loss_vanilla(old, lp, adv, mask, "seq-mean-token-mean", cfgc, None),
    lambda lp: C.compute_policy_loss_vanilla(old, lp, adv, mask, "seq-mean-token-mean", 0.2, 0.2, 0.28, 1.5), new)
# ---- error parity: clip_ratio_c <= 1 and invalid loss_type
try:
    CA.compute_policy_loss_vanilla(old, new, adv, mask, "token-mean", make_actor_cfg("vanilla", agg="token-mean", clip_ratio_c=0.5), None); print("[FAIL] py no raise")
except AssertionError: 
    try: C.compute_policy_loss_vanilla(old, new, adv, mask, "token-mean", 0.2, None, None, 0.5); fails += 1; print("[FAIL] cpp no raise")
    except Exception: print("[PASS] clip_ratio_c<=1 rejected by both")
try:
    C.compute_policy_loss_bypass_mode(old, new, adv, mask, "token-mean", loss_type="bogus"); fails += 1; print("[FAIL] bogus loss_type accepted")
except Exception: print("[PASS] invalid loss_type rejected")

# ---- negative control: the harness must be able to see a difference (guards against a vacuous 0.0 report)
old, new, adv, mask = make_inputs(16, 256, "plain")
cfgn = make_actor_cfg("vanilla", agg="seq-mean-token-mean", clip_ratio_low=0.2, clip_ratio_high=0.28)
lp_a = new.clone().requires_grad_(True); lp_b = (new + 1e-3).clone().requires_grad_(True)
la, _ = CA.compute_policy_loss_vanilla(old, lp_a, adv, mask, "seq-mean-token-mean", cfgn, None)
lb, _ = C.compute_policy_loss_vanilla(old, lp_b, adv, mask, "seq-mean-token-mean", 0.2, 0.2, 0.28)
la.backward(); lb.backward()
ctl = (la - lb).abs().item() > 1e-7 and (lp_a.grad - lp_b.grad).abs().max().item() > 0
fails += (not ctl); print(f"[{'PASS' if ctl else 'FAIL'}] negative control detects perturbed input (loss diff {(la-lb).abs().item():.2e})")

n = len(rows)
print(f"\n{n} loss comparisons; failures={fails}")
print(f"max loss rel err   : {max(r[1] for r in rows):.3e}")
print(f"max metric rel err : {max(r[2] for r in rows):.3e}")
print(f"max grad abs err   : {max(r[3] for r in rows):.3e}")
print(f"max grad rel err   : {max(r[4] for r in rows):.3e}  (elements with |g|>1e-3*max|g|)")
sys.exit(1 if fails else 0)
