"""JW01 Round 46 experience-transfer driver (derived from the Stage B driver; MODE=transfer). For each episode k of the frozen manifest it restores the saved start-goal selection, then executes the pre-registered candidate action sequences of JW01_REQ (json: {k: [{id, actions}]}) open-loop in the upstream simulator from the episode's own start state and records the same error components. No planning, no model inference. Original docstring: JW01 Stage B driver. Runs the UNMODIFIED upstream evaluation (evals.main --debug) and observes/controls it from outside.
Modes (env JW01_MODE): manifest = freeze the 96-episode manifest (upstream sequential start-goal sampling) and run the controls (initial state, zero action,
random action, recorded-action replay) on CPU/any device; verify = restart from saved generator states at a later episode and check the selection is unchanged;
plan = the JEPA-WM planning evaluation for episodes in JW01_BLOCK ("a-b" inclusive), per-episode planner seed from the manifest, results saved after every episode.
Env: JW01_OUT, JW01_TAG, JW01_MANIFEST (dir with manifest.json, gen_states.pt), JW01_BLOCK."""
import os, sys, time, json, re, runpy, logging, hashlib, numpy as np, torch
import evals.simu_env_planning.planning.plan_evaluator as pe
import evals.simu_env_planning.planning.gc_agent as ga
import evals.simu_env_planning.eval as ev
MODE = os.environ["JW01_MODE"]; OUT = os.environ["JW01_OUT"]; TAG = os.environ.get("JW01_TAG", MODE); MAN = os.environ.get("JW01_MANIFEST", OUT)
os.makedirs(OUT, exist_ok=True)
B0, B1 = (int(x) for x in os.environ.get("JW01_BLOCK", "0-95").split("-"))
SYNC = (lambda: torch.cuda.synchronize()) if torch.cuda.is_available() else (lambda: None)
T0 = time.time(); cur = {}; R = dict(tag=TAG, mode=MODE, episodes=[]); GEN = []; MANIFEST = []
REQ = json.load(open(os.environ["JW01_REQ"])) if MODE == "transfer" else {}
if MODE in ("plan", "verify", "transfer"):
    MANIFEST = json.load(open(f"{MAN}/manifest.json"))["episodes"]; GEN = torch.load(f"{MAN}/gen_states.pt", weights_only=True)
def np_(x): return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
# --- capture 'Sampled traj: traj id: X  Offset: Y' emitted by the upstream sampler
class H(logging.Handler):
    def emit(self, r):
        m = re.search(r"traj id: (\d+)\s+Offset: (\d+)", r.getMessage())
        if m: cur["traj_id"], cur["offset"] = int(m.group(1)), int(m.group(2))
logging.getLogger().addHandler(H()); logging.getLogger("evals.simu_env_planning.planning.plan_evaluator").addHandler(H())
_init = ev.init_module
def init_module(*a, **k):
    SYNC(); t = time.time(); m = _init(*a, **k); SYNC(); R["model_load_seconds"] = time.time() - t; return m
ev.init_module = init_module
_samp = pe.PlanEvaluator.sample_traj_segment_from_dset
def samp(self, *a, **k):
    r = _samp(self, *a, **k); obs, state, act, e_info = r
    cur.update(dset_state_first=np.array(state[0]), dset_state_last=np.array(state[-1]), actions_norm=act.detach().clone(), env_info=e_info, shape=str(e_info.get("shape"))); return r
pe.PlanEvaluator.sample_traj_segment_from_dset = samp
_set = pe.PlanEvaluator.set_episode
def set_episode(self, cfg, agent, env, ep_seed, task_idx=-1):
    r = _set(self, cfg, agent, env, ep_seed, task_idx=task_idx); init_obs, goal_obs = r[0], r[1]
    cur.update(ep_seed=int(ep_seed), init_visual=np_(init_obs["visual"]), goal_visual=np_(goal_obs["visual"]), state_g=np_(self.state_g), init_state=cur["dset_state_first"]); return r
pe.PlanEvaluator.set_episode = set_episode
_act = ga.GC_Agent.act
def act(self, *a, **k):
    r = _act(self, *a, **k); cur.setdefault("planned_actions_norm", []).append(np_(r)); return r
ga.GC_Agent.act = act
_an = pe.analyze_distances
def analyze(*a, **k):
    r = _an(*a, **k); cur["proprio_dist_to_goal"] = np.array(np_(r[0]), dtype=float)
    d = r[1]; items = d.items() if isinstance(d, dict) else [("all", d)]
    for key, v in items: cur[f"latent_dist_to_goal_{key}"] = np.array(np_(v), dtype=float)   # latent distance of every observed frame of the executed trajectory to the goal embedding
    return r
pe.analyze_distances = analyze
def errs(g, f):  # separate components of the upstream success test: agent position, block position, block angle
    ang = abs(g[4] - f[4]); ang = min(ang, 2 * np.pi - ang)
    return dict(agent_pos_err=float(np.linalg.norm(g[:2] - f[:2])), block_pos_err=float(np.linalg.norm(g[2:4] - f[2:4])), block_angle_err=float(ang), pos_err_4d=float(np.linalg.norm(g[:4] - f[:4])), success=bool(np.linalg.norm(g[:4] - f[:4]) < 20 and ang < np.pi / 9))
_un = pe.PlanEvaluator.unroll_agent
def unroll_agent(self, env, obs, info, actor, preprocessor=None):
    if MODE == "plan":
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
        SYNC(); t = time.time(); res = _un(self, env, obs, info, actor, preprocessor=preprocessor); SYNC(); wall = time.time() - t
        obses, rew, acts, infos, success, sd = res
        cur.update(unroll_seconds=wall, peak_gpu_gb=(torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None), success=bool(success), state_dist=float(sd),
                   actions_executed=np.stack([np_(a) for a in acts]), final_visual=np_(obses[-1]["visual"]), final_state=np_(infos[-1]["state"]), states_over_time=np.stack([np_(i["state"]) for i in infos]),
                   best_per_iter_cost=[list(map(float, c)) for c in self.prev_losses], elite_mean=[list(map(float, c)) for c in self.prev_elite_losses_mean], elite_std=[list(map(float, c)) for c in self.prev_elite_losses_std], n_plan_calls=len(self.prev_losses))
        cur.update(errs(cur["state_g"], cur["final_state"])); return res
    if MODE == "transfer":
        pre = self.agent.preprocessor; k = cur["k"]; initst = cur["init_state"]; g = cur["state_g"]; tr = {}
        for r in REQ.get(str(k), []):
            ex = torch.tensor(np.array(r["actions"], dtype=np.float32)).reshape(30, 2)
            _, rinfos = env.rollout(cur["ep_seed"], initst, ex, cur["env_info"]); f = np_(rinfos[-1]["state"]); tr[r["id"]] = errs(g, f); tr[r["id"]]["final_state"] = f.tolist()
        cur["transfer"] = tr
    # manifest / verify: controls. Physical zero action = no relative displacement; random = dataset action marginal (standard normal in normalised space), fixed per-episode seed
    pre = self.agent.preprocessor; k = cur["k"]; initst = cur["init_state"]; g = cur["state_g"]; ctr = {}
    zero_norm = pre.normalize_actions(torch.zeros(30, 2)).reshape(6, 10).float()
    def run(actor_):
        o = _un(self, env, obs, info, lambda td, steps_left, **kw: actor_, preprocessor=preprocessor); return o
    o0 = run(zero_norm); ctr["zero"] = errs(g, np_(o0[3][-1]["state"])); ctr["zero"]["final_state"] = np_(o0[3][-1]["state"]).tolist()
    if MODE == "manifest":
        gen = torch.Generator(device="cpu"); gen.manual_seed(50000 + k); rnd = torch.randn(6, 10, generator=gen)
        env.prepare(cur["ep_seed"], initst, env_info=cur["env_info"]); o1 = run(rnd); ctr["random"] = errs(g, np_(o1[3][-1]["state"])); ctr["random"]["final_state"] = np_(o1[3][-1]["state"]).tolist(); ctr["random"]["seed"] = 50000 + k
        _, ri = env.prepare(cur["ep_seed"], initst, env_info=cur["env_info"]); ctr["initial"] = errs(g, np_(ri["state"]))
        ex = pre.denormalize_actions(cur["actions_norm"]); _, rinfos = env.rollout(cur["ep_seed"], initst, ex, cur["env_info"]); ctr["replay_recorded_actions"] = errs(g, np_(rinfos[-1]["state"]))
        ctr["replay_vs_dataset_recorded_final"] = errs(cur["dset_state_last"], np_(rinfos[-1]["state"]))
        env.prepare(cur["ep_seed"], initst, env_info=cur["env_info"])
    cur["controls"] = ctr; return o0
pe.PlanEvaluator.unroll_agent = unroll_agent
_ev = pe.PlanEvaluator.eval
DUMMY = (1, 0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0, 0.0, -1.0, -1.0)
def eval_(self, cfg, agent, env, task_idx=-1, ep=0):
    k = int(ep)
    if MODE in ("plan", "verify", "transfer") and not (B0 <= k <= B1): return DUMMY
    cur.clear(); cur["k"] = k
    if MODE == "manifest": GEN.append(agent.local_generator.get_state().clone())
    else: agent.local_generator.set_state(GEN[k])
    if MODE == "plan": agent.local_gpu_generator.manual_seed(MANIFEST[k]["planner_seed"])
    t = time.time(); res = _ev(self, cfg, agent, env, task_idx=task_idx, ep=ep); cur["episode_total_seconds"] = time.time() - t
    if MODE in ("plan", "verify", "transfer"):
        m = MANIFEST[k]; ok = (cur["traj_id"], cur["offset"]) == (m["traj_id"], m["offset"]) and np.allclose(cur["state_g"], m["goal_state"]) and np.allclose(cur["init_state"], m["init_state"]); cur["manifest_match"] = bool(ok)
        if not ok: raise RuntimeError(f"episode {k}: selection differs from the frozen manifest: {cur['traj_id']},{cur['offset']} vs {m['traj_id']},{m['offset']}")
    arrs = {a: b for a, b in cur.items() if isinstance(b, np.ndarray) or (isinstance(b, list) and a == "planned_actions_norm")}
    if "planned_actions_norm" in arrs: arrs["planned_actions_norm"] = np.stack(arrs["planned_actions_norm"])
    np.savez_compressed(f"{OUT}/{TAG}_ep{k:03d}.npz", **arrs)
    meta = {a: b for a, b in cur.items() if not isinstance(b, (np.ndarray, torch.Tensor, list, dict)) or a in ("controls", "transfer") or a in ("best_per_iter_cost", "elite_mean", "elite_std")}
    meta.update(dict(episode=k, init_state=cur["init_state"].tolist(), goal_state=cur["state_g"].tolist(), dset_state_last=cur["dset_state_last"].tolist(), upstream_return=[float(x) for x in res]))
    meta.pop("env_info", None); R["episodes"].append(meta); json.dump(R, open(f"{OUT}/{TAG}_summary.json", "w"), indent=1, default=float)   # saved after every episode
    if MODE == "manifest":
        eps = [dict(episode=m["episode"], ep_seed=m["ep_seed"], traj_id=m["traj_id"], offset=m["offset"], planner_seed=20000 + m["episode"], shape=m["shape"], init_state=m["init_state"], goal_state=m["goal_state"]) for m in R["episodes"]]
        body = json.dumps(eps, sort_keys=True); json.dump(dict(episodes=eps, sha256=hashlib.sha256(body.encode()).hexdigest(), n=len(eps)), open(f"{OUT}/manifest.json", "w"), indent=1); torch.save(GEN, f"{OUT}/gen_states.pt")
    return res
pe.PlanEvaluator.eval = eval_
import atexit
atexit.register(lambda: (R.update(total_process_seconds=time.time() - T0, peak_gpu_gb_process=(torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None)), json.dump(R, open(f"{OUT}/{TAG}_summary.json", "w"), indent=1, default=float)))
sys.argv = ["evals.main"] + sys.argv[1:]
runpy.run_module("evals.main", run_name="__main__")
