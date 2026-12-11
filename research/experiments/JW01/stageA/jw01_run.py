"""JW01 Stage A driver: runs the unmodified upstream evaluation (evals.main --debug) and records, per episode, what the upstream code does not save.
Wraps (observes only, never alters arguments or results): PlanEvaluator.set_episode, .unroll_agent, .eval, and evals.simu_env_planning.eval.init_module.
Env: JW01_OUT (output dir), JW01_TAG (model tag). Usage: python jw01_run.py --fname CFG --debug [--devices cpu]"""
import os, sys, time, json, runpy, numpy as np, torch
import evals.simu_env_planning.planning.plan_evaluator as pe
import evals.simu_env_planning.eval as ev
OUT = os.environ["JW01_OUT"]; TAG = os.environ.get("JW01_TAG", "run"); os.makedirs(OUT, exist_ok=True)
SYNC = (lambda: torch.cuda.synchronize()) if torch.cuda.is_available() else (lambda: None)
T0 = time.time(); R = dict(tag=TAG, episodes=[]); cur = {}; counter = [0]
def np_(x): return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
_init = ev.init_module
def init_module(*a, **k):
    SYNC(); t = time.time(); m = _init(*a, **k); SYNC(); R["model_load_seconds"] = time.time() - t; return m
ev.init_module = init_module
_set = pe.PlanEvaluator.set_episode
def set_episode(self, cfg, agent, env, ep_seed, task_idx=-1):
    r = _set(self, cfg, agent, env, ep_seed, task_idx=task_idx); init_obs, goal_obs = r[0], r[1]
    cur.clear(); cur.update(ep_seed=int(ep_seed), init_visual=np_(init_obs["visual"]), goal_visual=np_(goal_obs["visual"]), init_proprio=np_(init_obs["proprio"]), goal_proprio=np_(goal_obs["proprio"]), state_g=np_(self.state_g)); return r
pe.PlanEvaluator.set_episode = set_episode
_un = pe.PlanEvaluator.unroll_agent
def unroll_agent(self, env, obs, info, actor, preprocessor=None):
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    SYNC(); t = time.time(); res = _un(self, env, obs, info, actor, preprocessor=preprocessor); SYNC(); wall = time.time() - t
    obses, rew, acts, infos, success, sd = res
    cur.update(unroll_seconds=wall, peak_gpu_gb=(torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None), success=bool(success), state_dist=float(sd),
               actions_executed=np.stack([np_(a) for a in acts]), final_visual=np_(obses[-1]["visual"]), final_state=np_(infos[-1]["state"]),
               states_over_time=np.stack([np_(i["state"]) for i in infos]), best_so_far_cost=[list(map(float, c)) for c in self.prev_losses],
               elite_mean=[list(map(float, c)) for c in self.prev_elite_losses_mean], elite_std=[list(map(float, c)) for c in self.prev_elite_losses_std], n_plan_calls=len(self.prev_losses))
    return res
pe.PlanEvaluator.unroll_agent = unroll_agent
_ev = pe.PlanEvaluator.eval
def eval_(self, cfg, agent, env, task_idx=-1, ep=0):
    res = _ev(self, cfg, agent, env, task_idx=task_idx, ep=ep); i = counter[0]; counter[0] += 1
    arrs = {k: v for k, v in cur.items() if isinstance(v, np.ndarray)}; np.savez_compressed(f"{OUT}/{TAG}_ep{i}.npz", **arrs)
    meta = {k: v for k, v in cur.items() if not isinstance(v, np.ndarray)}; meta.update(episode=i, ep_arg=int(ep), final_state=cur["final_state"].tolist(), goal_state=cur["state_g"].tolist(), upstream_return=[float(x) if isinstance(x, (int, float, np.floating, np.bool_)) else str(x) for x in res])
    R["episodes"].append(meta); json.dump(R, open(f"{OUT}/{TAG}_summary.json", "w"), indent=1, default=float); return res
pe.PlanEvaluator.eval = eval_
import atexit
atexit.register(lambda: (R.update(total_process_seconds=time.time() - T0, peak_gpu_gb_process=(torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None)), json.dump(R, open(f"{OUT}/{TAG}_summary.json", "w"), indent=1, default=float)))
sys.argv = ["evals.main"] + sys.argv[1:]
runpy.run_module("evals.main", run_name="__main__")
