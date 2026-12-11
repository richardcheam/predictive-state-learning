import numpy as np, json, sys
T='/private/tmp/claude-501/s/004538793312/scratchpad/r38/trk/'
conds=("Aonly","Acont","FT","FZ","RP","Joint","Bonly"); out={}
def dsp(pred,last,missing):   # displacement vector per camera; missing prediction -> copy-last imputation (zero displacement), counted separately
    d=pred-last; d=np.where(np.isnan(d),0.0,d); return d
for task,regs in (("A",("all","drawer_moves","free")),("C",("all","drawer_moves","block_moves","placement","free"))):
    b=np.load(T+f"base_{task}.npz"); gt=b['gt']-b['last']; gt=np.nan_to_num(gt)
    for cond in conds:
        for s in (0,1,2):
            p=np.load(T+f"track_{task}_{cond}_s{s}.npz"); pred=p['pred']; miss=(p['predn']==0)
            d=dsp(pred,b['last'],miss)
            for reg in regs:
                m=np.ones(len(gt),bool) if reg=='all' else b[reg]
                for ci,cam in enumerate(('top','front')):
                    e=np.linalg.norm(d[m,ci]-gt[m,ci],axis=1); e0=np.linalg.norm(gt[m,ci],axis=1)
                    out.setdefault(f"{task}|{reg}|{cam}|{cond}",[]).append(dict(impr=float(1-e.sum()/max(e0.sum(),1e-9)),err_px=float(e.mean()),copy_err_px=float(e0.mean()),
                        missing=float(miss[m,ci].mean()),spurious_px=float(np.linalg.norm(d[m,ci],axis=1).mean()),n=int(m.sum())))
json.dump(out,open('/private/tmp/claude-501/s/004538793312/scratchpad/r38/track_metrics.json','w'))
def f(k,key='impr'): v=[x[key] for x in out[k]]; return f"{np.mean(v):6.3f} [{' '.join(f'{x:5.2f}' for x in v)}]"
for task,regs in (("A",("drawer_moves","free")),("C",("drawer_moves","block_moves","placement","free"))):
    for reg in regs:
        for cam in ('top','front'):
            print(f"== {task} {reg} {cam}  (copy-last err px {np.mean([x['copy_err_px'] for x in out[f'{task}|{reg}|{cam}|Aonly']]):.2f}, n={out[f'{task}|{reg}|{cam}|Aonly'][0]['n']})   improvement over copy-last in drawer displacement [per seed]  |  missing rate  | spurious px")
            for c in conds: print(f"   {c:6s} {f(f'{task}|{reg}|{cam}|{c}')}  miss {np.mean([x['missing'] for x in out[f'{task}|{reg}|{cam}|{c}']]):.3f}  spur {np.mean([x['spurious_px'] for x in out[f'{task}|{reg}|{cam}|{c}']]):.2f}")
