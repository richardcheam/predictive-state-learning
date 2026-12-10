"""WM01 feasibility: baseline inference of the official LeWM PushT checkpoint under controlled physical variation.
No training, no model change. Run with the scratch venv (stable-worldmodel installed). Declared before running:
 - worlds: default; damping 0.3; damping 0.05; block centre of gravity shifted by (20, 0). Same start state per seed, same open-loop action sequence
   (sampled near the block in the default world, as the collection policy does) replayed in every world (paired).
 - 8 model steps per episode (frameskip 5 -> 40 env steps); teacher-forced one-step latent prediction from 3 context frames.
 - action input scale: raw env actions times s, s chosen on 12 calibration seeds (default world) from {0.25,0.5,1,2,4} (the dataset z-score
   statistics were not available: dataset is 13.1 GB compressed); evaluation on 32 disjoint seeds.
 - metrics: one-step latent MSE, copy-last latent MSE, their ratio, per world and per (privileged, analysis-only) block-motion label.
"""
import json, sys, time, resource
import numpy as np, torch, torch.nn.functional as F
import hydra
from omegaconf import OmegaConf
import stable_worldmodel as swm
from stable_worldmodel.envs.pusht.env import PushT

CK = sys.argv[1]; OUT = sys.argv[2]
torch.set_num_threads(4)
cfg = OmegaConf.create(json.load(open(f"{CK}/config.json")))
model = hydra.utils.instantiate(cfg)
sd = torch.load(f"{CK}/weights.pt", map_location="cpu", weights_only=True)
import re
def remap(k):  # checkpoint uses the transformers-4 ViT naming; the installed transformers 5 names differ (pure renaming, no numerical change)
    k = re.sub(r"^encoder\.encoder\.layer\.(\d+)\.attention\.attention\.(query|key|value)\.", lambda m: f"encoder.layers.{m[1]}.attention.{m[2][0]}_proj.", k)
    k = re.sub(r"^encoder\.encoder\.layer\.(\d+)\.attention\.output\.dense\.", r"encoder.layers.\1.attention.o_proj.", k)
    k = re.sub(r"^encoder\.encoder\.layer\.(\d+)\.intermediate\.dense\.", r"encoder.layers.\1.mlp.fc1.", k)
    k = re.sub(r"^encoder\.encoder\.layer\.(\d+)\.output\.dense\.", r"encoder.layers.\1.mlp.fc2.", k)
    return re.sub(r"^encoder\.encoder\.layer\.", "encoder.layers.", k)
sd = {remap(k): v for k, v in sd.items()}
print("load:", model.load_state_dict(sd, strict=True))
model.eval()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
WORLDS = {"default": {}, "damping0.3": {"damping": 0.3}, "damping0.05": {"damping": 0.05}, "cog+20": {"block_cog": (20.0, 0.0)}}
NSTEP, FS = 8, 5


def sample_actions(seed):
    env = PushT(); env.reset(seed=seed); rng = np.random.default_rng(10_000 + seed); acts = []
    for _ in range(NSTEP * FS):
        a = rng.uniform(-1, 1, 2) * env.action_scale; tgt = env.agent.position + a
        bp = np.array(env.block.position); tgt = np.clip(tgt, bp - 100, bp + 100)
        a = np.clip((tgt - env.agent.position) / env.action_scale, -1, 1); acts.append(a.astype(np.float32)); env.step(a)
    return np.stack(acts)


def run_world(seed, acts, kw):
    env = PushT(**kw); env.reset(seed=seed); fr = [env.render()]; bp = [np.array(env.block.position)]
    for i, a in enumerate(acts):
        env.step(a)
        if (i + 1) % FS == 0: fr.append(env.render()); bp.append(np.array(env.block.position))
    return np.stack(fr), np.stack(bp)


def embed(frames):
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255)[None]
    x = (x - MEAN) / STD
    with torch.no_grad(): return model.encode({"pixels": x})["emb"][0]


def errors(frames, acts, s):
    emb = embed(frames); A = torch.from_numpy(acts).view(NSTEP, FS * 2) * s
    with torch.no_grad(): ae = model.action_encoder(A[None])[0]
    out = []
    for k in range(2, NSTEP):
        with torch.no_grad(): p = model.predict(emb[None, k - 2:k + 1], ae[None, k - 2:k + 1])[0, -1]
        out.append((float(F.mse_loss(p, emb[k + 1])), float(F.mse_loss(emb[k], emb[k + 1]))))
    return np.array(out)


t0 = time.time(); res = {"worlds": list(WORLDS)}
cal = list(range(1000, 1012)); ev = list(range(2000, 2032))
cal_sc = {}
for s in (0.25, 0.5, 1, 2, 4, 6, 8, 12, 16, 32):  # first run used the declared grid up to 4 and hit its boundary (0.039 at 4); grid extended, both recorded
    e = []
    for sd_ in cal:
        a = sample_actions(sd_); fr, _ = run_world(sd_, a, {}); e.append(errors(fr, a, s))
    cal_sc[s] = float(np.mean([x[:, 0].mean() for x in e]))
print("calibration (default world, one-step mse):", cal_sc)
s_star = min(cal_sc, key=cal_sc.get); res["action_scale_calibration"] = cal_sc; res["action_scale_chosen"] = s_star
rows = []; leak = []
for sd_ in ev:
    a = sample_actions(sd_); data = {w: run_world(sd_, a, kw) for w, kw in WORLDS.items()}
    leak.append({w: int(np.abs(data[w][0][0].astype(int) - data["default"][0][0].astype(int)).max()) for w in WORLDS})
    for w, (fr, bp) in data.items():
        e = errors(fr, a, s_star); mv = np.linalg.norm(bp[3:NSTEP + 1] - bp[2:NSTEP], axis=1)
        mv_def = np.linalg.norm(data["default"][1][3:NSTEP + 1] - data["default"][1][2:NSTEP], axis=1)
        for j in range(len(e)): rows.append(dict(seed=sd_, world=w, step=j + 2, pred=e[j, 0], cpy=e[j, 1], block_move=float(mv[j]), block_move_default=float(mv_def[j])))
res["first_frame_max_pixel_difference_vs_default"] = {w: int(max(l[w] for l in leak)) for w in WORLDS}
import pandas as pd
df = pd.DataFrame(rows); df["ratio"] = df.pred / df.cpy; df["moving"] = df.block_move_default > 1.0
g = lambda d: dict(n=int(len(d)), pred=float(d.pred.mean()), copy=float(d.cpy.mean()), ratio_of_means=float(d.pred.mean() / d.cpy.mean()))
res["by_world"] = {w: g(d) for w, d in df.groupby("world")}
res["by_world_and_motion"] = {f"{w}|{'moving' if m else 'static'}": g(d) for (w, m), d in df.groupby(["world", "moving"])}
piv = df.pivot_table(index=["seed", "step"], columns="world", values="pred")
res["paired_pred_increase_vs_default_moving"] = {w: dict(mean=float((piv[w] - piv["default"])[df[df.world == "default"].set_index(["seed", "step"]).moving.reindex(piv.index)].mean()),
                                                         n=int(df[df.world == "default"].set_index(["seed", "step"]).moving.reindex(piv.index).sum())) for w in WORLDS if w != "default"}
res["paired_pred_increase_vs_default_static"] = {w: float((piv[w] - piv["default"])[~df[df.world == "default"].set_index(["seed", "step"]).moving.reindex(piv.index)].mean()) for w in WORLDS if w != "default"}
res["wall_seconds"] = round(time.time() - t0, 1); res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
res["torch"] = torch.__version__; res["params_trainable"] = sum(p.numel() for p in model.parameters())
json.dump(res, open(OUT, "w"), indent=1); df.to_csv(OUT.replace(".json", "_rows.csv"), index=False)
print(json.dumps(res, indent=1))
