"""OC01 data collection (Round 33): perturbed-expert, expert-only, random and branched trajectories
from the released Compositional-Continual-Learning-Benchmark CPU code (branch mujoco-cpu, e5e4c27).
Run from the benchmark repo root with its venv:
  python oc01_collect.py layout TASK N
  python oc01_collect.py collect TASK MODE N SEED0 OUT
  python oc01_collect.py branch TASK N SEED0 OUT
Privileged state ('priv') is stored for EVALUATION ONLY and never as a model input."""
import os, sys, time, json, numpy as np
import gymnasium as gym
from metaworld.wrappers import ProprioMultiImageObsWrapper
from metaworld.expert_policy import make_expert
CAMS = ["topview", "front"]; IMG = 64; REPEAT = 2; MAXA = int(os.environ.get('OC01_MAXA', 250))
PRIV = ["hand_x","hand_y","hand_z","grip","blk_x","blk_y","blk_z","drw_x","drw_y","drw_z"]

def make_env(task, seed):
    np.random.seed(seed)
    env = gym.make("Meta-World/MT1", env_name=task, seed=seed, render_mode="rgb_array", max_episode_steps=MAXA*REPEAT)
    return ProprioMultiImageObsWrapper(env, image_height=IMG, image_width=IMG, camera_names=CAMS)

def priv(env, obs):
    b = env.unwrapped
    p = np.full(len(PRIV), np.nan, np.float32)
    p[:3] = b.tcp_center; p[3] = obs["proprio"][6]
    for name, sl in (("obj", slice(4, 7)), ("drawer_link", slice(7, 10))):
        try: p[sl] = b.get_body_com(name)
        except Exception: pass
    return p

def act_noise(mode, rng, state):
    """returns a function (expert_action)->action; state holds random-segment memory"""
    def f(a):
        if mode == "expert": return a
        if mode == "noisy":
            if state.get("seg", 0) > 0:
                state["seg"] -= 1; return state["ra"]
            if rng.random() < 0.06:
                state["seg"] = int(rng.integers(3, 9)); state["ra"] = rng.uniform(-1, 1, 4).astype(np.float32); state["ra"][3] = rng.choice([-1, 1])
                return state["ra"]
            return np.clip(a + rng.normal(0, 0.3, 4), -1, 1).astype(np.float32)
        if mode == "random":
            state["v"] = 0.8 * state.get("v", np.zeros(4)) + 0.2 * rng.uniform(-1, 1, 4) * 2.2
            v = np.clip(state["v"], -1, 1).astype(np.float32)
            if rng.random() < 0.05: state["g"] = rng.choice([-1, 1])
            v[3] = state.get("g", -1); return v
    return f

def run(task, seed, mode, actions=None, rng_seed=0):
    env = make_env(task, seed); np.random.seed(seed)
    from gymnasium.utils import seeding
    env.unwrapped.np_random, _ = seeding.np_random(seed)  # layout selection uses this rng; fixes run-to-run nondeterminism
    obs, _ = env.reset(seed=seed)
    ex = make_expert(task); rng = np.random.default_rng(rng_seed); st = {}; fn = act_noise(mode, rng, st)
    O = [obs]; P = [priv(env, obs)]; A = []; S = []
    for t in range(MAXA if actions is None else len(actions)):
        a = fn(np.asarray(ex.get_action(obs["original_obs"]), np.float32)) if actions is None else actions[t]
        succ = False; done = False
        for _ in range(REPEAT):
            obs, r, te, tr, info = env.step(a); succ |= bool(info.get("success", 0.0)); done = bool(te or tr)
            if done: break
        O.append(obs); P.append(priv(env, obs)); A.append(np.asarray(a, np.float32)); S.append(succ)
        if done and actions is None: break
    env.close()
    return dict(img=np.stack([o["image"] for o in O]).astype(np.uint8), proprio=np.stack([o["proprio"] for o in O]),
                priv=np.stack(P), action=np.stack(A), success=np.array(S))

if __name__ == "__main__":
    m = sys.argv[1]
    if m == "layout":
        task, n = sys.argv[2], int(sys.argv[3]); xs = []
        for s in range(n):
            env = make_env(task, s); obs, _ = env.reset(seed=s); xs.append(priv(env, obs)[4:10]); env.close()
        xs = np.array(xs); print(task, "distinct initial layouts among", n, "seeds:", len({tuple(x.round(4)) for x in xs}))
    elif m == "collect":
        task, mode, n, s0, out = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
        R = {k: [] for k in ("img", "proprio", "priv", "action", "success")}; L = []; t0 = time.time()
        for i in range(n):
            r = run(task, s0 + i, mode, rng_seed=s0 + i)
            for k in R: R[k].append(r[k])
            L.append(len(r["action"]))
        np.savez_compressed(out, **{k: np.concatenate(v) for k, v in R.items() if k != "success"}, lengths=np.array(L),
                            seeds=np.arange(s0, s0 + n), success_any=np.array([x.any() for x in R["success"]]), priv_names=np.array(PRIV))
        print(json.dumps(dict(task=task, mode=mode, n=n, frames=int(sum(L)), secs=round(time.time() - t0, 1), succ=float(np.mean([x.any() for x in R["success"]])))))
    elif m == "branch":
        task, n, s0, out = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
        rng = np.random.default_rng(s0); B = []
        for i in range(n):
            seed = s0 + i; base = run(task, seed, "expert"); T = len(base["action"])
            Pb = base["priv"]; hd = Pb[:, :3]
            nb = np.linalg.norm(hd - Pb[:, 4:7], axis=1) < 0.06 if not np.isnan(Pb[0, 4]) else np.zeros(len(Pb), bool)
            nh = np.linalg.norm(hd - (Pb[:, 7:10] + np.array([0, -0.16, 0])), axis=1) < 0.06 if not np.isnan(Pb[0, 7]) else np.zeros(len(Pb), bool)
            cand = np.arange(3, max(4, T - 9)); cmask = (nb | nh)[cand]
            pool = cand[cmask] if (i % 2 == 0 and cmask.any()) else cand[~cmask] if (~cmask).any() else cand   # even seeds: contact branch points
            t0 = int(rng.choice(pool)); pre = base["action"][:t0]
            alts = [np.zeros((8, 4), np.float32)] + [np.repeat(np.concatenate([rng.uniform(-1, 1, 3), [rng.choice([-1, 1])]])[None].astype(np.float32), 8, 0) for _ in range(5)]
            alts.append(base["action"][t0:t0 + 8] if t0 + 8 <= T else np.zeros((8, 4), np.float32))
            for j, alt in enumerate(alts):
                r = run(task, seed, "expert", actions=np.concatenate([pre, alt])); B.append(dict(seed=seed, t0=t0, alt=j, **{k: v[t0:] if k != "action" else v[t0:] for k, v in r.items() if k != "success"}))
        np.savez_compressed(out, img=np.stack([b["img"] for b in B]), priv=np.stack([b["priv"] for b in B]), proprio=np.stack([b["proprio"] for b in B]),
                            action=np.stack([b["action"] for b in B]), seed=np.array([b["seed"] for b in B]), t0=np.array([b["t0"] for b in B]), alt=np.array([b["alt"] for b in B]))
        print("branch saved", len(B))
