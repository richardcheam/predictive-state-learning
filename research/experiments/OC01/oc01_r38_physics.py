import numpy as np, glob, json
D='/private/tmp/claude-501/s/004538793312/scratchpad/up2/data/'
res={}
for kind in ('expert','noisy'):
    P=[];
    for f in sorted(glob.glob(D+f'C_test_{kind}_*.npz')):
        d=np.load(f); L=d['lengths']; i=0
        for l in L:
            p=d['priv'][i:i+l+1]; P.append(p); i+=l+1
    rel=[];opened=[];bz=[];drel=[];succ_end=[]
    for p in P:
        drw0=p[0,7:10]; open_amt=np.linalg.norm(p[:,7:10]-drw0,axis=1)   # drawer displacement from its initial position
        near=np.linalg.norm(p[:,4:6]-p[:,7:9],axis=1)<0.12
        rel.append(p[near,4:7]-p[near,7:10]); opened.append(open_amt[near]); 
    rel=np.concatenate(rel); op=np.concatenate(opened)
    out={}
    for name,m in (('drawer_closed(<0.03)',op<0.03),('drawer_partly(0.03-0.1)',(op>=0.03)&(op<0.1)),('drawer_open(>=0.1)',op>=0.1)):
        out[name]=dict(n=int(m.sum()),block_z_mean=round(float(rel[m,2].mean()),3) if m.any() else None,block_z_min=round(float(rel[m,2].min()),3) if m.any() else None,
                        rel_y_mean=round(float(rel[m,1].mean()),3) if m.any() else None)
    res[kind]=out
# containment: block lower than drawer rim inside drawer footprint -> use relative height
print(json.dumps(res,indent=1))
# C branches: block/drawer endpoint spread when block near drawer
d=np.load(D.replace('data/','data_br/')+'C_branch.npz'); P=d['priv']; s=d['seed']; t0=d['t0']
rows=[]
for sd,tt in sorted(set(zip(s.tolist(),t0.tolist()))):
    m=(s==sd)&(t0==tt); Q=P[m]; st=Q[0,2]   # state at last context frame (index 2)
    hand_blk=np.linalg.norm(st[:3]-st[4:7]); blk_drw=np.linalg.norm(st[4:6]-st[7:9]); open_amt=None
    blk_end=Q[:,-1,4:7]; drw_end=Q[:,-1,7:10]
    rows.append(dict(seed=sd,hand_blk=round(float(hand_blk),3),blk_drw_xy=round(float(blk_drw),3),blk_spread=round(float(blk_end.std(0).mean()),4),drw_spread=round(float(drw_end.std(0).mean()),4)))
near_blk=[r for r in rows if r['hand_blk']<0.06]; near_drw=[r for r in rows if r['hand_blk']<0.06 and r['blk_drw_xy']<0.12]
print('C branch groups',len(rows),'hand near block',len(near_blk),'and block near drawer',len(near_drw))
print('block spread when hand near block: mean',np.mean([r['blk_spread'] for r in near_blk]) if near_blk else None,'; drawer spread when hand near handle:',np.mean([r['drw_spread'] for r in rows]))
json.dump(dict(res=res,rows=rows),open('phys.json','w'),indent=1)
