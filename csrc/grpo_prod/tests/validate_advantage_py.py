"""Parity: C++ multi-trajectory GRPO advantage (+ process / curriculum terms, bypass batch helpers)
vs the REAL Alkera Python (verl.trainer.main_ppo_sync, imported).  CPU only."""
import sys, os, math, collections
sys.path.insert(0, "/mnt/raid/grpo-alkera/src")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
import numpy as np, torch
from verl.protocol import DataProto
from verl.trainer import main_ppo_sync as M
from verl.trainer.ppo import core_algos as CA, rollout_corr_helper as R
import lberl_prod_py as C

GRPO = CA.AdvantageEstimator.GRPO
TOL = 1e-5
fails = 0
worst = dict(adv=0.0, metrics=0.0)
rng = np.random.default_rng(0)
torch.manual_seed(0)

def rel(a, b):
    d = abs(a - b); return d / abs(b) if abs(b) > 1e-12 else d

def tensor_err(a, b):
    """max abs err and max rel err (relative to max|b|, and elementwise where |b|>1e-3 max|b|)."""
    d = (a.double() - b.double()).abs()
    amax = d.max().item() if d.numel() else 0.0
    bmax = b.double().abs().max().item()
    sig = b.double().abs() > 1e-3 * max(bmax, 1e-30)
    r = (d / b.double().abs().clamp_min(1e-30))[sig].max().item() if sig.any() else 0.0
    return amax, r, bmax

def make_batch(n_prompts, per_prompt, bsz_target, L, reward_kind="random", mask_kind="float", masked_rows=False,
               underscore_uid=False, dup_index=False):
    """Rows = (prompt uid, session, output index) with several outputs per session, shuffled."""
    uids, keys, lens = [], [], []
    sess_rows = []
    for p in range(n_prompts):
        uid = (f"u{p}_x{p}" if underscore_uid else f"{p:08x}")
        for s in range(per_prompt):
            k = int(rng.integers(1, 4))
            for idx in range(k):
                sess_rows.append((uid, s, idx if not dup_index else 0))
    order = rng.permutation(len(sess_rows))[:bsz_target]
    rows = [sess_rows[i] for i in order]
    B = len(rows)
    uids = [r[0] for r in rows]
    keys = [f"{r[0]}_{r[1]}_{r[2]}" for r in rows]
    lens = torch.randint(1, L + 1, (B,))
    if masked_rows:
        lens[torch.arange(B) % 5 == 0] = 0
        lens[0] = L
    mask = (torch.arange(L)[None, :] < lens[:, None])
    rew = torch.zeros(B, L)
    last = (lens - 1).clamp_min(0)
    if reward_kind == "random":
        sc = torch.randn(B)
    elif reward_kind == "binary":
        sc = (torch.rand(B) > 0.6).float()
    elif reward_kind == "constant_float":      # every score identical but not exactly representable: zero-std "ties"
        sc = torch.full((B,), 0.7)
    elif reward_kind == "constant_zero":
        sc = torch.zeros(B)
    rew[torch.arange(B), last] = sc
    rew = rew * mask
    m = {"float": mask.float(), "int": mask.long(), "bool": mask}[mask_kind]
    return rew, m, uids, keys

def py_call(rew, mask, uids, keys, norm=True, pa=None):
    t = {"token_level_rewards": rew.clone(), "response_mask": mask.clone()}
    if pa is not None: t["process_advantages"] = pa.clone()
    data = DataProto.from_dict(tensors=t, non_tensors={"uid": np.array(uids, dtype=object)})
    out = M.compute_advantage_for_multi_trajectories(data, batch_keys=keys, adv_estimator=GRPO, norm_adv_by_std_in_grpo=norm)
    return out.batch["advantages"], out.batch["returns"]

def check(tag, rew, mask, uids, keys, norm=True, pa=None):
    global fails
    try:
        pa_, pr_ = py_call(rew, mask, uids, keys, norm, pa)
        py_exc = None
    except Exception as e:
        py_exc = e
    try:
        ca_, cr_ = C.compute_advantage_for_multi_trajectories(rew, mask, uids, keys, norm, pa)
        cpp_exc = None
    except Exception as e:
        cpp_exc = e
    if py_exc or cpp_exc:
        ok = bool(py_exc) and bool(cpp_exc); fails += (not ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {tag}: raise parity py={type(py_exc).__name__} cpp={type(cpp_exc).__name__}"); return
    a_abs, a_rel, amax = tensor_err(ca_, pa_)
    r_abs, r_rel, _ = tensor_err(cr_, pr_)
    bitexact = torch.equal(ca_, pa_) and torch.equal(cr_, pr_)
    ok = (a_abs <= TOL * max(amax, 1e-12) + 1e-12) and (r_abs <= TOL * max(amax, 1e-12) + 1e-12) and a_rel <= TOL and r_rel <= TOL
    fails += (not ok)
    worst["adv"] = max(worst["adv"], a_abs, r_abs)
    print(f"[{'PASS' if ok else 'FAIL'}] {tag}: adv_abs={a_abs:.2e} adv_rel={a_rel:.2e} (|adv|max={amax:.2e}) bitexact={bitexact}")

# ---------------- production-shaped batches
cfgs = [
    dict(n_prompts=8, per_prompt=32, bsz_target=256, L=2048),
    dict(n_prompts=8, per_prompt=32, bsz_target=256, L=49152),
]
for c in cfgs:
    for rk in ("random", "binary", "constant_float", "constant_zero"):
        for mk in ("float", "int", "bool"):
            if c["L"] == 49152 and (mk != "float" and rk not in ("random",)): continue
            for masked_rows in (False, True):
                if c["L"] == 49152 and rk in ("constant_zero",): continue
                rew, m, u, k = make_batch(reward_kind=rk, mask_kind=mk, masked_rows=masked_rows, **c)
                pa = None
                check(f"multi-traj bsz={len(u)} L={c['L']} {rk} mask={mk} maskedrows={masked_rows}", rew, m, u, k)
                if c["L"] != 49152 and mk == "float":
                    check(f"multi-traj bsz={len(u)} L={c['L']} {rk} norm_by_std=False maskedrows={masked_rows}", rew, m, u, k, norm=False)
                    pa = torch.randn_like(rew) * 0.1 * (torch.rand_like(rew) > 0.9)
                    check(f"multi-traj bsz={len(u)} L={c['L']} {rk} +process_advantages maskedrows={masked_rows}", rew, m, u, k, pa=pa)

# ---------------- structural edge cases
for tag, kw in [("underscore uids", dict(underscore_uid=True)), ("duplicate output index (ties in final-session pick)", dict(dup_index=True))]:
    rew, m, u, k = make_batch(8, 32, 256, 512, reward_kind="random", **kw)
    check(tag, rew, m, u, k)
# singleton groups: 1 session per prompt
rew, m, u, k = make_batch(64, 1, 64, 256, reward_kind="random")
check("singleton groups (1 session / prompt)", rew, m, u, k)
# bad key format
rew, m, u, k = make_batch(2, 4, 8, 16)
k2 = list(k); k2[3] = "nounderscores"
check("malformed batch key", rew, m, u, k2)
k3 = list(k); k3[2] = "a_b_notanint"
check("non-integer output index in key", rew, m, u, k3)

# ---------------- standalone GRPO advantage (uid-string wrapper) vs core_algos
for rk in ("random", "constant_float"):
    rew, m, u, k = make_batch(8, 32, 256, 1024, reward_kind=rk)
    pa_, pr_ = CA.compute_grpo_outcome_advantage(rew.clone(), m.clone(), np.array(u, dtype=object))
    ca_, cr_ = C.compute_grpo_outcome_advantage_uid(rew, m, u)
    ok = torch.equal(pa_, ca_) and torch.equal(pr_, cr_); fails += (not ok)
    print(f"[{'PASS' if ok else 'FAIL'}] grpo core {rk}: bitexact={ok}")

# ---------------- process_reward metrics
for zero in (False, True):
    rew, m, u, k = make_batch(8, 8, 64, 256)
    pa = torch.randn_like(rew) * (0 if zero else 1) * (torch.rand_like(rew) > 0.8)
    cm = C.process_reward_metrics(pa, m)
    rm = m.float()
    pprod = pa * m; active = (pprod != 0) & m.bool()
    pm = {"process_reward/token_ratio": active.float().sum().item() / max(1, m.sum().item()),
          "process_reward/advantage_mean": pprod[active].mean().item() if active.any() else 0.0}   # verbatim main_ppo_sync L2230-2238
    ok = all(rel(cm[x], pm[x]) <= TOL for x in pm); fails += (not ok)
    print(f"[{'PASS' if ok else 'FAIL'}] process_reward metrics (no active tokens={zero}) {cm}")

# ---------------- curriculum weighting: multi-step EMA state, real PPOTrainer method as reference
class FakeSelf:
    def __init__(self): self._curriculum_success_ema = {}; self._curriculum_observations = collections.defaultdict(int)
unbound = M.PPOTrainer._apply_curriculum_advantage_weights

def curriculum_case(tag, cfg_dict, steps=5, bsz=256, tasks=6):
    global fails
    fs = FakeSelf(); st = C.CurriculumState(); cc = C.CurriculumConfig()
    for kx, vx in cfg_dict.items(): setattr(cc, kx, vx)
    for step in range(steps):
        rew, m, u, k = make_batch(8, 32, bsz, 128, reward_kind="binary")
        task_of_uid = {}
        task_ids = []
        for x in u: task_ids.append(f"task{(hash(x) % 1000003) % tasks if False else int(x[:8], 16) % tasks if not x.startswith('u') else 0}")
        sw = [float(rng.choice([0.5, 1.0, 2.0])) for _ in range(len(u))]
        # base reward: make some tasks always succeed / always fail to trigger "inactive" weights
        base = []
        for tid in task_ids:
            t = int(tid[4:])
            base.append(1.0 if t % 3 == 0 else (0.0 if t % 3 == 1 else float(rng.random() > 0.5)))
        pa_, pr_ = py_call(rew, m, u, k)
        data = DataProto.from_dict(tensors={"advantages": pa_.clone(), "returns": pr_.clone(), "response_mask": m.clone()})
        pm = {}
        try:
            unbound(fs, data=data, batch_keys=k, task_ids=task_ids, static_weights=sw, base_reward_scores=base, config=cfg_dict, metrics=pm)
        except Exception as e:
            pm = e
        ca_, cr_ = C.compute_advantage_for_multi_trajectories(rew, m, u, k)
        try:
            ca2, cr2, cm = C.apply_curriculum_advantage_weights(ca_, cr_, k, task_ids, sw, base, cc, st)
        except Exception as e:
            cm = e
        if isinstance(pm, Exception) or isinstance(cm, Exception):
            ok = isinstance(pm, Exception) and isinstance(cm, Exception); fails += (not ok)
            print(f"[{'PASS' if ok else 'FAIL'}] curriculum {tag} step {step}: raise parity {type(pm).__name__}/{type(cm).__name__}"); return
        a_abs, a_rel, amax = tensor_err(ca2, data.batch["advantages"]); r_abs, _, _ = tensor_err(cr2, data.batch["returns"])
        m_rel = max(rel(cm[x], pm[x]) for x in pm); assert set(cm) == set(pm), (set(cm), set(pm))
        state_ok = (set(st.success_ema) == set(fs._curriculum_success_ema) and
                    all(rel(st.success_ema[t], fs._curriculum_success_ema[t]) <= 1e-12 for t in st.success_ema) and
                    dict(st.observations) == dict(fs._curriculum_observations))
        ok = a_abs <= TOL * max(amax, 1e-12) and r_abs <= TOL * max(amax, 1e-12) and m_rel <= TOL and state_ok
        fails += (not ok); worst["metrics"] = max(worst["metrics"], m_rel)
        print(f"[{'PASS' if ok else 'FAIL'}] curriculum {tag} step {step}: adv_abs={a_abs:.2e} metrics_rel={m_rel:.2e} state_match={state_ok} inactive_frac={cm['curriculum/inactive_task_fraction']:.2f}")

curriculum_case("defaults", {})
curriculum_case("custom thresholds", dict(ema_decay=0.5, min_observations=1, lower_success_rate=0.2, upper_success_rate=0.7, inactive_weight=0.1))
curriculum_case("invalid ema_decay", dict(ema_decay=1.0), steps=1)
curriculum_case("invalid thresholds", dict(lower_success_rate=0.9, upper_success_rate=0.5), steps=1)
curriculum_case("negative inactive_weight", dict(inactive_weight=-0.1), steps=1)

# ---------------- bypass batch helpers
b = 16; L = 64
lp = torch.randn(b, L); rl = lp + 0.05 * torch.randn(b, L); msk = (torch.rand(b, L) > 0.2).float(); msk[0, 0] = 1
batch = {"rollout_log_probs": rl, "response_mask": msk, "old_log_probs": lp}
pb = DataProto.from_dict(tensors={k_: v_.clone() for k_, v_ in batch.items()})
from omegaconf import OmegaConf
R.apply_bypass_mode(pb, OmegaConf.create({"bypass_mode": True}), OmegaConf.create({"loss_mode": "vanilla"}))
cb, mode = C.apply_bypass_mode({k_: v_.clone() for k_, v_ in batch.items()})
ok = torch.equal(pb.batch["old_log_probs"], cb["old_log_probs"]) and mode == "bypass_mode"; fails += (not ok)
print(f"[{'PASS' if ok else 'FAIL'}] apply_bypass_mode (old_log_probs <- rollout_log_probs)")
try: C.apply_bypass_mode({"response_mask": msk}); fails += 1; print("[FAIL] missing rollout_log_probs accepted")
except Exception as e: print(f"[PASS] apply_bypass_mode without rollout_log_probs raises ({type(e).__name__})")
for kw in (dict(), dict(rollout_is="token", rollout_is_threshold=2.0), dict(rollout_is="sequence", rollout_is_threshold="0.5_3.0", rollout_rs="token_k3", rollout_rs_threshold=0.02)):
    pb = DataProto.from_dict(tensors={k_: v_.clone() for k_, v_ in batch.items()})
    cfg = OmegaConf.create({"rollout_is": kw.get("rollout_is"), "rollout_is_threshold": kw.get("rollout_is_threshold", 2.0), "rollout_is_batch_normalize": False,
                            "rollout_rs": kw.get("rollout_rs"), "rollout_rs_threshold": kw.get("rollout_rs_threshold")})
    pb, pmet = R.compute_rollout_correction_and_add_to_batch(pb, cfg)
    cb, cmet = C.compute_rollout_correction_and_add_to_batch({k_: v_.clone() for k_, v_ in batch.items()}, **kw)
    ok = torch.equal(pb.batch["response_mask"], cb["response_mask"]) and set(pmet) == set(cmet) and all(rel(cmet[x], pmet[x]) <= TOL for x in pmet)
    if "rollout_is_weights" in pb.batch.keys():
        ok = ok and torch.equal(pb.batch["rollout_is_weights"], cb["rollout_is_weights"])
    else:
        ok = ok and "rollout_is_weights" not in cb
    fails += (not ok); print(f"[{'PASS' if ok else 'FAIL'}] compute_rollout_correction_and_add_to_batch {kw}")

print(f"\nfailures={fails}; worst advantage abs err {worst['adv']:.3e}; worst curriculum-metric rel err {worst['metrics']:.3e}")
sys.exit(1 if fails else 0)
