"""Round 38: drawer tracking from decoded predicted images (evaluation only). The tracker (green-pixel centroid per camera, thresholds fixed in Round 37 on A frames
and validated on A_val real frames in oc01_r38_validate.py) is frozen before any C prediction is scored.
Usage: python oc01_r38_track.py DATADIR CKPTDIR OUTDIR DEVICE"""
import sys, numpy as np, torch; sys.path.insert(0, __file__.rsplit('/', 1)[0])
import oc01_baselines as ob
dd, ck, out, dev = sys.argv[1:5]; CTX, HOR = ob.CTX, ob.HOR
def cent(x):   # x (B,6,64,64) in [0,1] -> per camera centroid (B,2,2) (x,y) in px, green count (B,2)
    res = []; cnt = []
    yy, xx = torch.meshgrid(torch.arange(64, device=x.device).float(), torch.arange(64, device=x.device).float(), indexing="ij")
    for ci in range(2):
        c = x[:, 3 * ci:3 * ci + 3]; m = ((c[:, 1] - c[:, 0]) > 25 / 255) & ((c[:, 1] - c[:, 2]) > 10 / 255); n = m.sum((1, 2)).float()
        cx = (m * xx).sum((1, 2)) / n.clamp(min=1); cy = (m * yy).sum((1, 2)) / n.clamp(min=1); cc = torch.stack([cx, cy], 1); cc[n == 0] = float("nan"); res.append(cc); cnt.append(n)
    return torch.stack(res, 1), torch.stack(cnt, 1)
import os
for task, split, stride in (("A", "A_val", 1), ("C", "C_test", 2)):
    sp = ob.Split(ob.files(dd, [f"{split}_*.npz"]), dev); idx = np.arange(0, len(sp.win), stride); fl = ob.contact_flags(sp)
    gtc, gtn, lastc, lastn = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(idx), 256):
            x, pr, ac, _ = sp.batch(idx[i:i + 256]); c, n = cent(x[:, CTX + HOR - 1]); l, ln = cent(x[:, CTX - 1]); gtc.append(c.cpu()); gtn.append(n.cpu()); lastc.append(l.cpu()); lastn.append(ln.cpu())
    base = dict(idx=idx, gt=torch.cat(gtc).numpy(), gtn=torch.cat(gtn).numpy(), last=torch.cat(lastc).numpy(), lastn=torch.cat(lastn).numpy(), **{k: v[idx] for k, v in fl.items()}, ep=sp.ep[idx])
    for cond in ("Aonly", "Bonly", "Acont", "FT", "FZ", "RP", "Joint"):
        for s in (0, 1, 2):
            net = ob.Net().to(dev); net.load_state_dict(torch.load(f"{ck}/{cond}_s{s}.pt", map_location=dev, weights_only=True)["model"]); net.eval(); pc, pn = [], []
            with torch.no_grad():
                for i in range(0, len(idx), 256):
                    x, pr, ac, _ = sp.batch(idx[i:i + 256]); zp, pp, zc = net.rollout(x, pr, ac); c, n = cent(net.decode(zp[:, -1])); pc.append(c.cpu()); pn.append(n.cpu())
            np.savez_compressed(f"{out}/track_{task}_{cond}_s{s}.npz", pred=torch.cat(pc).numpy(), predn=torch.cat(pn).numpy())
            print(task, cond, s, flush=True)
    np.savez_compressed(f"{out}/base_{task}.npz", **base)
