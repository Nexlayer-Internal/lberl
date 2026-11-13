"""Parity: C++ rollout-correction entry points vs the REAL Alkera Python (imported, not copied)."""
import sys, math, itertools
sys.path.insert(0, "/mnt/raid/grpo-alkera/src")
sys.path.insert(0, "/home/nexlayer/lberl-prod/csrc/grpo_prod/build")
import torch
from verl.trainer.ppo import rollout_corr_helper as R
import lberl_prod_py as C

torch.manual_seed(0)
TOL = 1e-5
fails = 0
worst = 0.0

def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12) if abs(b) > 1e-12 else abs(a - b)

def cmp_metrics(tag, cm, pm):
    global fails, worst
    if set(cm) != set(pm):
        fails += 1; print(f"[FAIL] {tag}: key mismatch cpp-only={set(cm)-set(pm)} py-only={set(pm)-set(cm)}"); return
    w = 0.0
    for k in pm:
        a, b = cm[k], pm[k]
        if math.isnan(a) and math.isnan(b): continue
        w = max(w, rel(a, b))
    worst = max(worst, w)
    ok = w <= TOL
    fails += (not ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {tag}: {len(pm)} metrics max_rel={w:.3e}")

def make(bsz, L, kind):
    lp = torch.randn(bsz, L) * 0.3 - 1.5
    rl = lp + torch.randn(bsz, L) * 0.05
    lens = torch.randint(1, L + 1, (bsz,))
    if kind == "allmasked_rows":
        lens[::3] = 0
        lens[0] = L  # keep at least one valid token overall
    mask = (torch.arange(L)[None, :] < lens[:, None]).float()
    if kind == "ties":
        rl = lp.clone()
    return lp * mask, rl * mask, mask

cases = [(8, 64, "plain"), (8, 64, "allmasked_rows"), (8, 64, "ties"), (256, 2048, "plain"),
         (256, 2048, "allmasked_rows"), (256, 49152, "plain")]
cfgs = [
    dict(),
    dict(rollout_is="token", rollout_is_threshold=2.0),
    dict(rollout_is="sequence", rollout_is_threshold=2.0),
    dict(rollout_is="sequence", rollout_is_threshold="0.5_5.0"),
    dict(rollout_is="token", rollout_is_threshold=2.0, rollout_is_batch_normalize=True),
    dict(rollout_rs="token_k1", rollout_rs_threshold="0.8_1.25"),
    dict(rollout_rs="seq_sum_k3", rollout_rs_threshold=0.01),
    dict(rollout_rs="seq_mean_k2,token_k3", rollout_rs_threshold="0.01,0.05"),
    dict(rollout_is="token", rollout_is_threshold=1.5, rollout_rs="seq_max_k2", rollout_rs_threshold=0.002),
]
for (b, L, kind), cfg in itertools.product(cases, cfgs):
    if b == 256 and L == 49152 and cfg not in (cfgs[0], cfgs[2], cfgs[8]): continue
    lp, rl, mask = make(b, L, kind)
    kw = dict(rollout_is_batch_normalize=False); kw.update(cfg)
    pw, pm, pmet = R.compute_rollout_correction_and_rejection_mask(old_log_prob=lp, rollout_log_prob=rl, response_mask=mask, **cfg)
    cw, cm, cmet = C.compute_rollout_correction_and_rejection_mask(lp, rl, mask, **cfg)
    tag = f"corr b={b} L={L} {kind} {cfg}"
    cmp_metrics(tag, cmet, pmet)
    mm = (pm - cm).abs().max().item()
    ww = 0.0
    if (pw is None) != (cw is None):
        fails += 1; print("[FAIL] weights presence", tag)
    elif pw is not None:
        pwt = pw.batch["rollout_is_weights"]
        ww = ((pwt - cw).abs() / pwt.abs().clamp_min(1e-12)).max().item() if True else 0
        ww = min(ww, (pwt - cw).abs().max().item()) if ww > TOL else ww
    ok = mm == 0 and ww <= TOL
    fails += (not ok)
    if not ok: print(f"[FAIL] mask/weights {tag} mask_diff={mm} w_rel={ww}")

for b, L, kind in cases:
    lp, rl, mask = make(b, L, kind)
    cmp_metrics(f"compact b={b} L={L} {kind}", C.compute_compact_offpolicy_metrics(lp, rl, mask),
                R.compute_compact_offpolicy_metrics(lp, rl, mask))
    if L <= 2048 or True:
        tot = mask.sum(-1) + torch.randint(0, 50, (b,)).float()
        for t in (None, tot):
            cmp_metrics(f"detailed b={b} L={L} {kind} tot={t is not None}",
                        C.compute_detailed_offpolicy_metrics(lp, rl, mask, t),
                        R.compute_detailed_offpolicy_metrics(lp, rl, mask, t))
# RS threshold with lower>upper: Alkera has no ordering check -> must not raise in either
lp, rl, mask = make(8, 64, "plain")
pm = R.compute_rollout_correction_and_rejection_mask(lp, rl, mask, rollout_rs="token_k1", rollout_rs_threshold="1.5_0.7")
cm = C.compute_rollout_correction_and_rejection_mask(lp, rl, mask, rollout_rs="token_k1", rollout_rs_threshold="1.5_0.7")
ok = (pm[1] - cm[1]).abs().max().item() == 0
fails += (not ok); print(f"[{'PASS' if ok else 'FAIL'}] RS lower>upper threshold parity (no ordering check)")
# error parity
for bad in (torch.zeros(4, 8),):
    try: R.compute_rollout_correction_and_rejection_mask(torch.zeros(4,8), torch.zeros(4,8), bad); raise SystemExit("py no raise")
    except ValueError: pass
    try: C.compute_rollout_correction_and_rejection_mask(torch.zeros(4,8), torch.zeros(4,8), bad); raise SystemExit("cpp no raise")
    except ValueError: print("[PASS] all-masked batch raises ValueError in both")
print(f"worst metric rel err {worst:.3e}; failures {fails}")
sys.exit(1 if fails else 0)
