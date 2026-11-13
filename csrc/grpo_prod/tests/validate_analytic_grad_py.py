"""Analytic dL/dlogprob (C++) vs Python autograd of the REAL Alkera reference, production shapes."""
import sys, os, math, itertools
sys.path.insert(0, "/mnt/raid/grpo-alkera/src")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
import torch
from verl.trainer.ppo import core_algos as CA
from verl.workers.config.actor import FSDPActorConfig, PolicyLossConfig
from verl.trainer.config.algorithm import RolloutCorrectionConfig
import lberl_prod_py as C

torch.manual_seed(5)
fails = 0; rows = []

def actor_cfg(loss_mode, agg, rc=None, c=3.0):
    return FSDPActorConfig(strategy="fsdp2", clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.28, loss_agg_mode=agg, rollout_n=32,
                           ppo_micro_batch_size_per_gpu=1, ppo_mini_batch_size=8, clip_ratio_c=c,
                           policy_loss=PolicyLossConfig(loss_mode=loss_mode, rollout_correction=rc or RolloutCorrectionConfig()))

def cmp(tag, a, b, elementwise=True):
    global fails
    if torch.isnan(a).any() or torch.isnan(b).any():   # degenerate batch (every token rejected -> 0/0 normaliser): NaN pattern must match
        ok = torch.equal(torch.isnan(a), torch.isnan(b)) and torch.equal(a[~torch.isnan(a)], b[~torch.isnan(b)])
        fails += (not ok); print(f"[{'PASS' if ok else 'FAIL'}] {tag}: degenerate all-rejected batch, NaN pattern identical={ok}"); return
    d = (a.double() - b.double()).abs(); gmax = b.double().abs().max().item()
    sig = b.double().abs() > 1e-3 * max(gmax, 1e-30)
    rel = (d / b.double().abs().clamp_min(1e-30))[sig].max().item() if sig.any() else 0.0
    ab = d.max().item()
    ok = ab <= 1e-5 * max(gmax, 1e-12) + 1e-12 and (rel <= 1e-5 or not elementwise)
    fails += (not ok); rows.append((ab, rel))
    print(f"[{'PASS' if ok else 'FAIL'}] {tag}: abs={ab:.2e} rel={rel:.2e} (|g|max={gmax:.2e})")

def data(b, L, kind):
    lens = torch.randint(max(1, L // 8), L + 1, (b,))
    if kind == "masked": lens[1::3] = 0; lens[0] = L
    mask = (torch.arange(L)[None, :] < lens[:, None]).float()
    old = (torch.randn(b, L) * 0.3 - 1.5)
    lp = old + torch.randn(b, L) * (6.0 if kind == "extreme" else 0.2)
    if kind == "extreme": lp[0, :4] = old[0, :4] + 25; lp[1, :4] = old[1, :4] - 25; lp[2, :2] = old[2, :2] + 20; lp[2, 2:4] = old[2, 2:4] - 20
    adv = torch.randn(b, 1).expand(b, L).clone()
    adv[::5] = 0
    return old * mask, lp * mask, adv * mask, mask, torch.rand(b, L) * 2 * mask, (old + torch.randn(b, L) * 0.2) * mask

aggs = ["seq-mean-token-mean", "token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm"]
for (b, L), kind in itertools.product([(8, 64), (256, 2048), (256, 49152)], ["plain", "masked", "extreme"]):
    if L == 49152 and kind == "extreme": continue
    old, lp0, adv, mask, isw, ref = data(b, L, kind)
    for agg in aggs:
        if L == 49152 and agg not in aggs[:2]: continue
        cfg = actor_cfg("vanilla", agg)
        for w in (None, isw):
            if L == 49152 and w is not None: continue
            lp = lp0.clone().requires_grad_(True)
            CA.compute_policy_loss_vanilla(old, lp, adv, mask, agg, cfg, w)[0].backward()
            cmp(f"vanilla b={b} L={L} {kind} {agg} isw={w is not None}", C.policy_loss_vanilla_grad(old, lp0, adv, mask, agg, 0.2, 0.2, 0.28, 3.0, 1, None, None, None, w), lp.grad)
        if L != 49152:
            lp = lp0.clone().requires_grad_(True)
            CA.compute_policy_loss_reinforce(old, lp, adv, mask, agg, cfg, isw)[0].backward()
            cmp(f"reinforce b={b} L={L} {kind} {agg}", C.policy_loss_reinforce_grad(adv, mask, agg, 1, None, None, None, isw), lp.grad)
        for v in ([dict(loss_type="ppo_clip")] + ([dict(loss_type="ppo_clip", rollout_rs="token_k3", rollout_rs_threshold=0.05),
                    dict(loss_type="reinforce", rollout_is="token", rollout_is_threshold=2.0, rollout_rs="seq_mean_k2", rollout_rs_threshold=0.01),
                    dict(loss_type="reinforce", rollout_is="sequence", rollout_is_threshold="0.5_3.0", rollout_is_batch_normalize=True)] if L != 49152 else [])):
            rc = RolloutCorrectionConfig(bypass_mode=True, **{**dict(rollout_is=None), **v})
            bc = actor_cfg("bypass_mode", agg, rc)
            lp = lp0.clone().requires_grad_(True)
            try: CA.compute_policy_loss_bypass_mode(old, lp, adv, mask, agg, bc)[0].backward()
            except Exception as e: print(f"[INFO] python raised for {kind} {v}: {type(e).__name__}"); continue
            kw = {k: v[k] for k in v if k != "loss_type"}
            g = C.policy_loss_bypass_mode_grad(old, lp0, adv, mask, agg, 0.2, 0.2, 0.28, 3.0, v["loss_type"], kw.get("rollout_is"), kw.get("rollout_is_threshold", 2.0),
                                               kw.get("rollout_is_batch_normalize", False), kw.get("rollout_rs"), kw.get("rollout_rs_threshold"))
            cmp(f"bypass b={b} L={L} {kind} {agg} {v}", g, lp.grad)
        for kind_kl in ("k1", "abs", "k2", "k3", "k1+", "k3+", "abs+"):
            if L == 49152 and kind_kl not in ("k3", "k1"): continue
            lp = lp0.clone().requires_grad_(True)
            (CA.agg_loss(CA.kl_penalty(lp, ref, kind_kl), mask, agg) * 0.37).backward()
            cmp(f"kl {kind_kl} b={b} L={L} {kind} {agg}", C.kl_loss_grad(lp0, ref, mask, kind_kl, agg, 0.37), lp.grad, elementwise=("k3" not in kind_kl))

# dual-clip: exact boundary / zero-adv / non-default c (python boundary rows constructed with ratio exactly == bounds)
b, L = 16, 64
old = torch.zeros(b, L); lp0 = torch.randn(b, L) * 0.4
def exact_log(target):
    n = torch.log(torch.tensor(target, dtype=torch.float32)); cands = [n]
    lo = hi = n
    for _ in range(40):
        lo = torch.nextafter(lo, torch.tensor(-1e9)); hi = torch.nextafter(hi, torch.tensor(1e9)); cands += [lo, hi]
    cands = torch.stack(cands); e = torch.exp(cands)
    hit = (e == torch.tensor(target, dtype=torch.float32)).nonzero()
    return cands[hit[0, 0]].item() if len(hit) else None
found = []
for j, t in enumerate([1.28, 0.8, 3.0, 1.0]):
    n = exact_log(float(torch.tensor(t, dtype=torch.float32)))
    assert n is not None, t
    lp0[:, j] = n; found.append(t)
adv = torch.tensor([0.0, 0.7, -0.7, -2.5] * 4)[:, None].expand(b, L).clone()
mask = torch.ones(b, L); mask[3] = 0; mask[10] = 0
for c in (3.0, 1.5):
    for agg in aggs:
        cfg = actor_cfg("vanilla", agg, c=c)
        lp = lp0.clone().requires_grad_(True)
        CA.compute_policy_loss_vanilla(old, lp, adv * mask, mask, agg, cfg, None)[0].backward()
        cmp(f"boundary ratios {found} dual-clip c={c} {agg}", C.policy_loss_vanilla_grad(old, lp0, adv * mask, mask, agg, 0.2, 0.2, 0.28, c), lp.grad)

print(f"\n{len(rows)} analytic-vs-Python-autograd comparisons; failures={fails}; max abs err {max(r[0] for r in rows):.3e}; max rel err {max(r[1] for r in rows):.3e}")
sys.exit(1 if fails else 0)
