"""LP02 (Round 42) end-of-training latent energy analysis on validation windows (evaluation only).
Usage: python lp02_offset.py DATA_DIR OUT.json CKPT_DIR_LP01 CKPT_DIR_LP02 BASE_CKPT_DIR [device]
Reports per run: mean energy ||mu||^2 and variance energy of encoded latents (per sample, h1..h3 pooled), variance fraction = var/(var+mean energy),
predicted-vs-encoded residual relative to target variance, and the pre-registered offset-domination flag (variance fraction < 0.5)."""
import sys, json, numpy as np, torch
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "OC01")); import oc01_baselines as ob
D, OUT, C1, C2, CB = sys.argv[1:6]; dev = sys.argv[6] if len(sys.argv) > 6 else "cpu"; ob.HOR = 3; out = {}
SRC = {"P": lambda T, s: f"{CB}/{T}only_s{s}.pt", "L1": lambda T, s: f"{C1}/L1_{T}_s{s}.pt", "V": lambda T, s: f"{C2}/V_{T}_s{s}.pt", "VM": lambda T, s: f"{C2}/VM_{T}_s{s}.pt"}
for T in "AB":
    sp = ob.Split(ob.files(D, [f"{T}_val_*.npz"]), dev); idx = np.arange(0, len(sp.win), 4)
    for c, f in SRC.items():
        if c == "VM" and T == "B": continue
        for s in range(3):
            net = ob.Net().to(dev); net.load_state_dict(torch.load(f(T, s), map_location=dev, weights_only=True)["model"]); net.eval(); ZE = []; ZP = []
            with torch.no_grad():
                for i in range(0, len(idx), 128):
                    x, pr, ac, _ = sp.batch(idx[i:i + 128]); zp, pp, zc = net.rollout(x, pr, ac); ZE.append(net.enc(x[:, 3:6].flatten(0, 1)).view(len(x), 3, -1).cpu()); ZP.append(zp.cpu())
            ZE = torch.cat(ZE); ZP = torch.cat(ZP); mu = ZE.mean(0, keepdim=True)   # horizon-specific mean, as in the training denominator
            me = float((mu ** 2).sum(-1).mean()); ve = float(((ZE - mu) ** 2).sum(-1).mean()); rel = float(((ZP - ZE) ** 2).sum() / ((ZE - mu) ** 2).sum())
            out[f"{T}|{c}|{s}"] = dict(mean_energy=me, var_energy=ve, variance_fraction=ve / (ve + me), pred_residual_rel_to_variance=rel, offset_dominated=bool(ve / (ve + me) < 0.5), cosine=float(torch.nn.functional.cosine_similarity(ZP, ZE, dim=-1).mean()))
            print(T, c, s, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[f"{T}|{c}|{s}"].items()}, flush=True)
json.dump(out, open(OUT, "w"), indent=1)
