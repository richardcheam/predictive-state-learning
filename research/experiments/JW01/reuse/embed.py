"""Frozen DINOv2 ViT-S/14 features (no training) for the initial, intended-goal and achieved-final observations of the 96 Stage B episodes.
Feature v(o) = [CLS, mean patch token] each L2-normalised then concatenated / sqrt(2) (unit norm). Input: the saved 224x224 uint8 frames, ImageNet normalisation.
Usage: embed.py STAGEB_RESULTS OUT.npz"""
import sys, numpy as np, torch, glob
R, OUT = sys.argv[1:3]
m = torch.hub.load(f"{__import__('os').path.expanduser('~')}/.cache/torch/hub/facebookresearch_dinov2_main", "dinov2_vits14", source="local").eval()
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def emb(x):
    x = (torch.from_numpy(x).float() / 255. - mean) / std
    with torch.no_grad(): t = m.forward_features(x)
    c = torch.nn.functional.normalize(t["x_norm_clstoken"], dim=-1); p = torch.nn.functional.normalize(t["x_norm_patchtokens"].mean(1), dim=-1)
    return (torch.cat([c, p], -1) / 2 ** 0.5).numpy()
d = {k: [] for k in ("init", "goal", "final")}; st = {k: [] for k in ("init_state", "goal_state", "final_state")}
for k in range(96):
    a = np.load(f"{R}/b{1 if k < 48 else 2}_ep{k:03d}.npz")
    for n, key in (("init", "init_visual"), ("goal", "goal_visual"), ("final", "final_visual")): d[n].append(emb(a[key][-1:])[0])
    st["init_state"].append(a["init_state"]); st["goal_state"].append(a["state_g"]); st["final_state"].append(a["final_state"])
np.savez(OUT, **{k: np.stack(v) for k, v in {**d, **st}.items()}); print({k: np.stack(v).shape for k, v in d.items()})
