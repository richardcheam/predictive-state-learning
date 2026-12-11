"""Round 40 baseline-only feasibility check of the proposed functional tests (evaluation only; no network training).
Usage: python oc01_r40_feasibility.py DATADIR CKPTDIR OUT.json DEVICE TASK(A|B)
Ridge readouts (lambda fixed a priori = 1.0, standardised features) are fitted in closed form on latents of the pixel baseline."""
import sys, json, numpy as np, torch
sys.path.insert(0, __file__.rsplit('/', 1)[0]); import oc01_baselines as ob
dd, ck, out, dev, task = sys.argv[1:6]; H = 8; ob.HOR = H; CTX = ob.CTX
sp = ob.Split(ob.files(dd, [f"{task}_val_*.npz"]), dev); idx = np.arange(0, len(sp.win), 2); ep = sp.ep[idx]
def feats(x):   # x (N,6,64,64) true frames -> image-derived observable targets, nan if undefined
    f = []
    yy, xx = torch.meshgrid(torch.arange(64., device=x.device) / 64, torch.arange(64., device=x.device) / 64, indexing="ij")
    for ci in range(2):
        c = x[:, 3 * ci:3 * ci + 3]; arm = (c[:, 0] > .45) & (c[:, 1] < .3) & (c[:, 2] < .3); grn = ((c[:, 1] - c[:, 0]) > 25 / 255) & ((c[:, 1] - c[:, 2]) > 10 / 255)
        for m in (arm, grn):
            n = m.sum((1, 2)).float(); cx = (m * xx).sum((1, 2)) / n.clamp(min=1); cy = (m * yy).sum((1, 2)) / n.clamp(min=1)
            cx[n == 0] = float("nan"); cy[n == 0] = float("nan"); f += [cx, cy, (n / 4096).sqrt()]
    return torch.stack(f, 1)
NAMES = [f"{cam}_{o}_{k}" for cam in ("top", "front") for o in ("arm", "drawer") for k in ("x", "y", "size")]
def ridge(Xtr, Ytr, lam=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Z = (Xtr - mu) / sd; Z1 = np.c_[Z, np.ones(len(Z))]; W = np.linalg.solve(Z1.T @ Z1 + lam * np.eye(Z1.shape[1]), Z1.T @ Ytr)
    return lambda X: np.c_[(X - mu) / sd, np.ones(len(X))] @ W
def r2(Y, P): return 1 - ((Y - P) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0).clip(1e-12)
res = {}
for s in (0, 1, 2):
    net = ob.Net().to(dev); net.load_state_dict(torch.load(f"{ck}/{task}only_s{s}.pt", map_location=dev, weights_only=True)["model"]); net.eval()
    ZE, ZP, F, PXE, PXP, PXC = [], [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(idx), 128):
            x, pr, ac, _ = sp.batch(idx[i:i + 128]); zp, pp, zc = net.rollout(x, pr, ac)
            ze = net.enc(x[:, CTX:CTX + H].flatten(0, 1)).view(len(x), H, -1)
            ZE.append(ze.cpu()); ZP.append(zp.cpu()); F.append(torch.stack([feats(x[:, CTX + h]) for h in range(H)], 1).cpu())
            dp = net.decode(zp.flatten(0, 1)).view(len(x), H, 6, 64, 64); de = net.decode(ze.flatten(0, 1)).view(len(x), H, 6, 64, 64); tr = x[:, CTX:CTX + H]; last = x[:, CTX - 1:CTX]
            PXP.append(((dp - tr) ** 2).mean((2, 3, 4)).cpu()); PXE.append(((de - tr) ** 2).mean((2, 3, 4)).cpu()); PXC.append(((last - tr) ** 2).mean((2, 3, 4)).cpu())
    ZE, ZP, F, PXE, PXP, PXC = [torch.cat(v).numpy() for v in (ZE, ZP, F, PXE, PXP, PXC)]
    tr = ep % 2 == 0; te = ~tr; R = {"norm_ratio_pred_over_enc": (np.linalg.norm(ZP, axis=2).mean(0) / np.linalg.norm(ZE, axis=2).mean(0)).round(2).tolist(),
        "cosine_pred_enc": ((ZP * ZE).sum(2) / (np.linalg.norm(ZP, axis=2) * np.linalg.norm(ZE, axis=2))).mean(0).round(2).tolist(),
        "pixel_mse_pred_decode": PXP.mean(0).round(5).tolist(), "pixel_mse_enc_decode": PXE.mean(0).round(5).tolist(), "pixel_mse_copy_last": PXC.mean(0).round(5).tolist(), "targets": {}}
    for h in (0, 2, 5, 7):
        T = dict(n_test=int((te).sum()), ceiling_E_to_E=[], transfer_E_to_P=[], transfer_E_to_Pcal=[], control_P_to_P=[], n_defined=[])
        mu_e, sd_e = ZE[tr, h].mean(0), ZE[tr, h].std(0) + 1e-6; mu_p, sd_p = ZP[tr, h].mean(0), ZP[tr, h].std(0) + 1e-6
        ZPc = (ZP[:, h] - mu_p) / sd_p * sd_e + mu_e     # unsupervised per-dimension moment matching of predicted to encoded latents (no labels used)
        for j in range(F.shape[2]):
            ok = ~np.isnan(F[:, h, j]); a, b = ok & tr, ok & te; T["n_defined"].append(int(b.sum()))
            if a.sum() < 50 or b.sum() < 50: [T[k].append(None) for k in ("ceiling_E_to_E", "transfer_E_to_P", "transfer_E_to_Pcal", "control_P_to_P")]; continue
            fE = ridge(ZE[a, h], F[a, h, j:j + 1]); fP = ridge(ZP[a, h], F[a, h, j:j + 1]); y = F[b, h, j:j + 1]
            T["ceiling_E_to_E"].append(float(r2(y, fE(ZE[b, h]))[0])); T["transfer_E_to_P"].append(float(r2(y, fE(ZP[b, h]))[0])); T["transfer_E_to_Pcal"].append(float(r2(y, fE(ZPc[b]))[0])); T["control_P_to_P"].append(float(r2(y, fP(ZP[b, h]))[0]))
        R["targets"][f"h{h + 1}"] = T
    res[f"s{s}"] = R; print("seed", s, "done", flush=True)
res["target_names"] = NAMES; json.dump(res, open(out, "w"), indent=1)
