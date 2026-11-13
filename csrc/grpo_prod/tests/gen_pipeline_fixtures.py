"""Generate end-to-end fixtures for tests/test_pipeline.cpp from the REAL Alkera Python
(advantage stage -> bypass_mode loss -> autograd).  Run once; the C++ test then needs no Python.

  LBERL_REF_SRC=/mnt/raid/grpo-alkera/src python gen_pipeline_fixtures.py
"""
import sys, os, collections
REF = os.environ.get("LBERL_REF_SRC", "/mnt/raid/grpo-alkera/src")
sys.path.insert(0, REF)
from pathlib import Path
import numpy as np, torch
from verl.protocol import DataProto
from verl.trainer import main_ppo_sync as M
from verl.trainer.ppo import core_algos as CA
from verl.workers.config.actor import FSDPActorConfig, PolicyLossConfig
from verl.trainer.config.algorithm import RolloutCorrectionConfig

OUT = Path(__file__).resolve().parent / "fixtures"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(7)
torch.manual_seed(7)

def wt(f, name, t):
    t = t.detach().cpu()
    dt = "f" if t.is_floating_point() else "i"
    flat = t.to(torch.float64 if dt == "f" else torch.int64).reshape(-1).tolist()
    f.write(f"T {name} {dt} {t.dim()} {' '.join(map(str, t.shape))}\n")
    f.write(" ".join(repr(float(x)) if dt == "f" else str(int(x)) for x in flat) + "\n")
def ws(f, name, lst): f.write(f"S {name} {len(lst)}\n" + "\n".join(lst) + "\n")
def wd(f, name, lst): f.write(f"D {name} {len(lst)}\n" + " ".join(repr(float(x)) for x in lst) + "\n")
def wm(f, name, d): f.write(f"M {name} {len(d)}\n" + "\n".join(f"{k} {float(v)!r}" for k, v in d.items()) + "\n")
def wc(f, k, v): f.write(f"C {k} {v}\n")

def make_step(n_prompts, per_prompt, bsz, L, reward_kind, masked_rows, n_tasks):
    sess = []
    for p in range(n_prompts):
        for s in range(per_prompt):
            for idx in range(int(rng.integers(1, 4))): sess.append((f"{p:04x}ab", s, idx, p))
    rows = [sess[i] for i in rng.permutation(len(sess))[:bsz]]
    B = len(rows)
    uid = [r[0] for r in rows]; keys = [f"{r[0]}_{r[1]}_{r[2]}" for r in rows]
    lens = torch.randint(1, L + 1, (B,))
    if masked_rows: lens[torch.arange(B) % 5 == 0] = 0; lens[0] = L
    mask = (torch.arange(L)[None, :] < lens[:, None]).float()
    sc = {"random": torch.randn(B), "binary": (torch.rand(B) > 0.5).float(), "const": torch.full((B,), 0.7)}[reward_kind]
    rew = torch.zeros(B, L); rew[torch.arange(B), (lens - 1).clamp_min(0)] = sc; rew *= mask
    task_ids = [f"task{r[3] % n_tasks}" for r in rows]
    return rew, mask, uid, keys, task_ids

SCEN = [
    dict(name="prod_bypass_ppoclip", steps=1, reward="random", masked=True, process=True, curriculum=False,
         loss_type="ppo_clip", agg="seq-mean-token-mean", rollout_is=None, rollout_rs=None),
    dict(name="curriculum_3steps_ema", steps=3, reward="binary", masked=False, process=False, curriculum=True,
         loss_type="ppo_clip", agg="seq-mean-token-mean", rollout_is=None, rollout_rs=None),
    dict(name="reinforce_is_rs", steps=1, reward="random", masked=True, process=False, curriculum=False,
         loss_type="reinforce", agg="token-mean", rollout_is="token", rollout_is_threshold=2.0,
         rollout_rs="token_k3", rollout_rs_threshold=0.05),
    dict(name="edge_constant_rewards_masked", steps=1, reward="const", masked=True, process=False, curriculum=False,
         loss_type="ppo_clip", agg="seq-mean-token-sum", rollout_is=None, rollout_rs=None),
]
CUR = dict(ema_decay=0.75, min_observations=2, lower_success_rate=0.05, upper_success_rate=0.85, inactive_weight=0.25)

class FakeSelf:
    def __init__(self): self._curriculum_success_ema = {}; self._curriculum_observations = collections.defaultdict(int)

for sc in SCEN:
    path = OUT / f"pipeline_{sc['name']}.txt"
    B, L = 96, 192
    fs = FakeSelf()
    with open(path, "w") as f:
        for k in ("loss_type", "agg", "rollout_is", "rollout_rs"): wc(f, k, sc.get(k) or "none")
        wc(f, "rollout_is_threshold", sc.get("rollout_is_threshold", 2.0)); wc(f, "rollout_rs_threshold", sc.get("rollout_rs_threshold", "none"))
        wc(f, "clip_low", 0.2); wc(f, "clip_high", 0.28); wc(f, "clip_c", 3.0)
        wc(f, "curriculum", int(sc["curriculum"]))
        for k, v in CUR.items(): wc(f, f"cur_{k}", v)
        wc(f, "steps", sc["steps"])
        for s in range(sc["steps"]):
            rew, mask, uid, keys, task_ids = make_step(8, 12, B, L, sc["reward"], sc["masked"], 5)
            pa = (torch.randn(rew.shape) * 0.1 * (torch.rand(rew.shape) > 0.9)) if sc["process"] else None
            t = {"token_level_rewards": rew.clone(), "response_mask": mask.clone()}
            if pa is not None: t["process_advantages"] = pa.clone()
            data = DataProto.from_dict(tensors=t, non_tensors={"uid": np.array(uid, dtype=object)})
            out = M.compute_advantage_for_multi_trajectories(data, batch_keys=keys, adv_estimator=CA.AdvantageEstimator.GRPO)
            adv, ret = out.batch["advantages"], out.batch["returns"]
            metrics = {}
            if pa is not None:
                pp = pa * mask; active = (pp != 0) & mask.bool()
                metrics["process_reward/token_ratio"] = active.float().sum().item() / max(1, mask.sum().item())
                metrics["process_reward/advantage_mean"] = pp[active].mean().item() if active.any() else 0.0
            sw = [float(rng.choice([0.5, 1.0, 2.0])) for _ in range(B)]
            base = [1.0 if int(tk[4:]) % 3 == 0 else (0.0 if int(tk[4:]) % 3 == 1 else float(rng.random() > 0.5)) for tk in task_ids]
            if sc["curriculum"]:
                data2 = DataProto.from_dict(tensors={"advantages": adv.clone(), "returns": ret.clone(), "response_mask": mask.clone()})
                M.PPOTrainer._apply_curriculum_advantage_weights(fs, data=data2, batch_keys=keys, task_ids=task_ids, static_weights=sw,
                                                                 base_reward_scores=base, config=CUR, metrics=metrics)
                adv, ret = data2.batch["advantages"], data2.batch["returns"]
            wt(f, f"rm_scores_{s}", rew); wt(f, f"response_mask_{s}", mask); ws(f, f"uid_{s}", uid); ws(f, f"keys_{s}", keys)
            if pa is not None: wt(f, f"process_adv_{s}", pa)
            ws(f, f"task_ids_{s}", task_ids); wd(f, f"static_weights_{s}", sw); wd(f, f"base_{s}", base)
            wt(f, f"adv_{s}", adv); wt(f, f"ret_{s}", ret); wm(f, f"advmetrics_{s}", metrics)
        # loss stage on the last step's advantages (bypass: old_log_prob = rollout_log_prob)
        rollout_lp = (torch.randn(B, L) * 0.3 - 1.5) * mask
        cur_lp = (rollout_lp + torch.randn(B, L) * 0.1) * mask
        rc = RolloutCorrectionConfig(bypass_mode=True, loss_type=sc["loss_type"], rollout_is=sc.get("rollout_is"),
                                     rollout_is_threshold=sc.get("rollout_is_threshold", 2.0), rollout_rs=sc.get("rollout_rs"),
                                     rollout_rs_threshold=sc.get("rollout_rs_threshold"))
        cfg = FSDPActorConfig(strategy="fsdp2", clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.28, loss_agg_mode=sc["agg"], rollout_n=32,
                              ppo_micro_batch_size_per_gpu=1, ppo_mini_batch_size=8, policy_loss=PolicyLossConfig(loss_mode="bypass_mode", rollout_correction=rc))
        lp = cur_lp.clone().requires_grad_(True)
        loss, lm = CA.compute_policy_loss_bypass_mode(rollout_lp, lp, adv, mask, sc["agg"], cfg)
        loss.backward()
        wt(f, "rollout_lp", rollout_lp); wt(f, "cur_lp", cur_lp)
        wd(f, "loss", [loss.item()]); wt(f, "grad", lp.grad); wm(f, "lossmetrics", lm)
    print("wrote", path, "loss", loss.item(), "n_metrics", len(lm))
