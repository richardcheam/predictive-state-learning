"""OC01 Round 33 throughput smoke test. ENGINEERING ONLY: minimal action-conditioned pixel predictor
(conv encoder + MLP dynamics on 3 context frames + conv decoder), no privileged state, no compatibility
mechanism. Its loss values must not be used to select anything. Usage: python oc01_timing.py SECONDS device file.npz [...]"""
import sys, time, json, resource, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
CTX, HOR = 3, 3
def windows(files):
    X, Pr, A = [], [], []
    for f in files:
        d = np.load(f); L = d["lengths"]; i = j = 0
        for l in L:
            img = d["img"][i:i+l+1]; pr = d["proprio"][i:i+l+1]; ac = d["action"][j:j+l]
            for t in range(0, l + 1 - (CTX + HOR) + 1):
                X.append((i + t, i + t + CTX + HOR)); A.append((j + t, j + t + CTX + HOR - 1))
            i += l + 1; j += l
        yield d, X, A
class Net(nn.Module):
    def __init__(s, zd=128):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        s.enc = nn.Sequential(c(6, 32), c(32, 64), c(64, 128), c(128, 256), nn.Flatten(), nn.Linear(4096, zd))
        s.dec_fc = nn.Linear(zd, 4096)
        d = lambda i, o: nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU())
        s.dec = nn.Sequential(d(256, 128), d(128, 64), d(64, 32), nn.ConvTranspose2d(32, 6, 4, 2, 1))
        s.dyn = nn.Sequential(nn.Linear(CTX * (zd + 4 + 7), 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, zd))
    def decode(s, z): return torch.sigmoid(s.dec(s.dec_fc(z).view(-1, 256, 4, 4)))
def main():
    secs, dev = float(sys.argv[1]), sys.argv[2]; files = sys.argv[3:]
    torch.manual_seed(0); rng = np.random.default_rng(0)
    imgs, prs, acts, idx = [], [], [], []; io = jo = 0
    for f in files:
        d = np.load(f); imgs.append(d["img"]); prs.append(d["proprio"]); acts.append(d["action"]); L = d["lengths"]; i = j = 0
        for l in L:
            for t in range(0, l + 1 - (CTX + HOR) + 1): idx.append((io + i + t, jo + j + t))
            i += l + 1; j += l
        io += len(d["img"]); jo += len(d["action"])
    IM = torch.from_numpy(np.concatenate(imgs)).to(dev); PR = torch.from_numpy(np.concatenate(prs)).to(dev); AC = torch.from_numpy(np.concatenate(acts)).to(dev)
    idx = np.array(idx); n = len(idx); print("windows", n, "frames", len(IM), "img MB", IM.numel() / 1e6)
    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3); B = 64
    npar = sum(p.numel() for p in net.parameters()); print("params", npar)
    def frames(ix): return IM[ix].permute(0, 3, 1, 2).float() / 255.
    t0 = time.time(); step = 0; losses = []
    while time.time() - t0 < secs:
        b = idx[rng.integers(0, n, B)]; fi = torch.from_numpy(b[:, 0:1] + np.arange(CTX + HOR)).to(dev); ai = torch.from_numpy(b[:, 1:2] + np.arange(CTX + HOR - 1)).to(dev)
        # frames fi (B,6), actions: action t takes frame t -> t+1; ai aligned to window start
        x = IM[fi].permute(0, 1, 4, 2, 3).float() / 255.  # B,6,6,64,64
        z = net.enc(x.flatten(0, 1)).view(B, CTX + HOR, -1); pr = PR[fi]; a = AC[ai]
        recon = F.mse_loss(net.decode(z[:, :CTX].flatten(0, 1)), x[:, :CTX].flatten(0, 1))
        ctx_z = [z[:, k] for k in range(CTX)]; ctx_a = [a[:, k] for k in range(CTX)]; ctx_p = [pr[:, k] for k in range(CTX)]; pl = 0
        for h in range(HOR):
            inp = torch.cat([torch.cat([ctx_z[k], ctx_a[k], ctx_p[k]], -1) for k in range(CTX)], -1)
            zn = ctx_z[-1] + net.dyn(inp); pl = pl + F.mse_loss(net.decode(zn), x[:, CTX + h])
            ctx_z = ctx_z[1:] + [zn]; ctx_a = ctx_a[1:] + [a[:, CTX + h] if CTX + h < a.shape[1] else a[:, -1]]; ctx_p = ctx_p[1:] + [pr[:, CTX + h]]
        loss = recon + pl / HOR; opt.zero_grad(); loss.backward(); opt.step(); step += 1; losses.append(loss.detach())
        if step == 20: t_ss = time.time(); step_ss = step
    if dev == 'mps': torch.mps.synchronize()
    el = time.time() - t0; losses = [float(x) for x in torch.stack(losses).cpu()]
    ss = (step - step_ss) / (time.time() - t_ss) if step > 20 else float('nan')
    mem = torch.mps.driver_allocated_memory() / 2**30 if dev == "mps" else 0
    print(json.dumps(dict(device=dev, steps=step, secs=round(el, 1), steps_per_s_overall=round(step / el, 2), steps_per_s_steady=round(ss, 2), batch=B, samples_per_s_steady=round(ss * B),
        loss_first=round(float(np.mean(losses[:10])), 4), loss_last=round(float(np.mean(losses[-10:])), 4), mps_gb=round(mem, 2),
        rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2), params=npar)))
main()
