"""Descriptive diagnosis of the probe failure from saved checkpoints (no training, no new probe fitting)."""
import sys, json, numpy as np, torch; sys.path.insert(0, __file__.rsplit('/', 1)[0])
import oc01_baselines as ob
dd, runs, dev = sys.argv[1], sys.argv[2], sys.argv[3]; out = {}
for cond, task in (("Aonly", "A"), ("Bonly", "B")):
    for s in (0, 1, 2):
        net = ob.Net().to(dev); net.load_state_dict(torch.load(f"{runs}/{cond}_s{s}.pt", map_location=dev, weights_only=True)["model"]); net.eval()
        sp = ob.Split(ob.files(dd, ob.EVAL[task]), dev); idx = np.random.default_rng(0).choice(len(sp.win), 1500, replace=False); st = {k: [] for k in ("zr_norm", "zp_norm", "cos", "step_real", "step_pred", "zdist", "dec_real", "dec_pred", "copy")}
        with torch.no_grad():
            for i in range(0, len(idx), 250):
                x, pr, ac, _ = sp.batch(idx[i:i + 250]); zp, pp, zc = net.rollout(x, pr, ac); zr = net.enc(x[:, ob.CTX + ob.HOR - 1]); zl = zc[:, -1]; gt = x[:, ob.CTX + ob.HOR - 1]; last = x[:, ob.CTX - 1]
                z3 = zp[:, -1]; st["zr_norm"].append(zr.norm(dim=1).cpu()); st["zp_norm"].append(z3.norm(dim=1).cpu()); st["cos"].append(torch.cosine_similarity(zr, z3, dim=1).cpu())
                st["step_real"].append((zr - zl).norm(dim=1).cpu()); st["step_pred"].append((z3 - zl).norm(dim=1).cpu()); st["zdist"].append((z3 - zr).norm(dim=1).cpu())
                st["dec_real"].append(((net.decode(zr) - gt) ** 2).mean((1, 2, 3)).cpu()); st["dec_pred"].append(((net.decode(z3) - gt) ** 2).mean((1, 2, 3)).cpu()); st["copy"].append(((last - gt) ** 2).mean((1, 2, 3)).cpu())
        out[f"{cond}_s{s}"] = {k: float(torch.cat(v).mean()) for k, v in st.items()}
json.dump(out, open(sys.argv[4], "w"), indent=1)
for k, v in out.items(): print(k, {a: round(b, 4) for a, b in v.items()})
