import numpy as np, json
T='trk/'; conds=("Aonly","Acont","RP","Joint","FT","FZ","Bonly")
for task in ("A","C"):
    b=np.load(T+f"base_{task}.npz"); gt=np.nan_to_num(b['gt']-b['last']); m=b['drawer_moves']
    for cam,ci in (('top',0),('front',1)):
        g=gt[m,ci]; big=np.linalg.norm(g,axis=1)>np.percentile(np.linalg.norm(g,axis=1),50)
        print(f"== {task} drawer-moving windows, {cam}: n={m.sum()}, median |true disp| {np.median(np.linalg.norm(g,axis=1)):.2f}px, mean {np.linalg.norm(g,axis=1).mean():.2f}px")
        for c in conds:
            cs=[];ms=[]
            for s in (0,1,2):
                p=np.load(T+f"track_{task}_{c}_s{s}.npz"); d=np.nan_to_num(p['pred']-b['last'])[m,ci]; miss=(p['predn'][m,ci]==0).mean()
                cs.append(np.corrcoef(d.ravel(),g.ravel())[0,1] if d.std()>1e-6 else np.nan); ms.append(miss)
            print(f"   {c:6s} corr(pred disp, true disp) per seed {np.round(cs,2)}  missing {np.mean(ms):.2f}")
