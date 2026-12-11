import pickle, json, numpy as np
D=pickle.load(open('p2_frames.pkl','rb')); P1=json.load(open('p1.json'))['rows']
RES=[64,128,256]; CAM=['top','front']
def green(img): c=img.astype(int); return ((c[...,1]-c[...,0])>25)&((c[...,1]-c[...,2])>10)
def cent(mask):
    n=mask.sum(); 
    if n==0: return None,0
    yy,xx=np.nonzero(mask); return np.array([xx.mean()+0.5,yy.mean()+0.5]),int(n)   # pixel-centre convention
# colour calibration of native block from seed 50000 at 256 (seg labelled), other seeds are evaluation
cal=[]
for rec,bg,dg in [(D[50000][0][256][i],D[50000][1],D[50000][2]) for i in range(0,len(D[50000][0][256]),3)]:
    for ci in range(2):
        sg=rec['seg'][ci]; mk=(sg[...,0]==bg)&(sg[...,1]==5)
        if mk.sum()>0: cal.append(rec['native'][ci][mk].astype(int))
cal=np.concatenate(cal); mu=np.median(cal,0); print('native block colour (median RGB, calibration)',mu, 'spread',cal.std(0).round(1))
def det_native(img,thr=30): return (np.abs(img.astype(int)-mu).sum(-1)<thr)
def det_recol(img): c=img.astype(int); return (c[...,0]>180)&(c[...,2]>180)&(c[...,1]<90)
def pct(a,q=(10,50,90,99)): return [round(float(np.percentile(a,x)),2) for x in q] if len(a) else None
OUT={}
seeds=[s for s in D if s!=50000]   # evaluation episodes exclude calibration episode
for H in RES:
  for ci,cn in enumerate(CAM):
    for cond in ('native','recol','seg'):
        miss=fp=vis=tot=0; err_seg=[]; err_proj=[]; disp_noise=[]; disp_sig=[]; prec=[]; rec_=[]
        for s in seeds:
            fr,bg,dg=D[s][0][H],D[s][1],D[s][2]; prev=None
            for rec in fr:
                sg=rec['seg'][ci]; truth=(sg[...,0]==bg)&(sg[...,1]==5); tc,tn=cent(truth)
                img=rec['native' if cond=='native' else 'recol'][ci]
                mk=truth if cond=='seg' else (det_native(img) if cond=='native' else det_recol(img)); c,n=cent(mk)
                tot+=1; vis+=tn>0
                if tn>0:
                    miss+=(n==0)
                    if n>0:
                        err_seg.append(np.linalg.norm(c-tc)); err_proj.append(np.linalg.norm(c-rec['pb'][ci])); inter=(mk&truth).sum(); prec.append(inter/n); rec_.append(inter/tn)
                else: fp+=(n>0)
                cur=(c if (n>0) else None, rec['pb'][ci], tn>0)
                if prev is not None and prev[0] is not None and cur[0] is not None:
                    disp_noise.append(np.linalg.norm((cur[0]-prev[0])-(cur[1]-prev[1]))); 
                if prev is not None: disp_sig.append(np.linalg.norm(cur[1]-prev[1]))
                prev=cur
        OUT[f'block|{H}|{cn}|{cond}']=dict(visible_rate=vis/tot, missing_when_visible=miss/max(vis,1), false_pos_when_invisible=fp/max(tot-vis,1),
            centroid_err_vs_visible_px=pct(err_seg), centroid_err_vs_projection_px=pct(err_proj), precision_p50=float(np.median(prec)) if prec else None, recall_p50=float(np.median(rec_)) if rec_ else None,
            disp_noise_px=pct(disp_noise), true_disp_px=pct(disp_sig), n=tot)
    # drawer
    nz=[]; sig=[]; stat=[]; miss=0; tot=0
    for s in seeds:
        fr=D[s][0][H]; prev=None
        for rec in fr:
            c,n=cent(green(rec['native'][ci])); tot+=1; miss+=(n==0)
            if prev is not None and prev[0] is not None and c is not None:
                dm=c-prev[0]; dt=rec['pd'][ci]-prev[1]; sig.append(np.linalg.norm(dt)); nz.append(np.linalg.norm(dm-dt*np.array([1,1])))
                if np.linalg.norm(dt)<0.02*H/64: stat.append(np.linalg.norm(dm))
            prev=(c,rec['pd'][ci])
    OUT[f'drawer|{H}|{cn}']=dict(missing=miss/tot, static_noise_px=pct(stat), true_disp_px=pct(sig), moving_pairs=int((np.array(sig)>0.3*H/64).sum()))
# physical dependency signal in pixels (closed vs open final block position difference), projected with each camera at each resolution (using frame 0 camera pose of seed 50001)
rec=D[50001][0]
for H in RES:
    for ci,cn in enumerate(CAM):
        sig=[]; 
        # approximate px-per-metre using cpp (cm/px) at block depth; lateral component only along image axes -> use full 3-D difference norm (upper bound) and horizontal (x,y) norm only (top view lateral)
        cpp=np.mean([r['cpp'][ci] for r in rec[H]])
        fin=np.array([np.linalg.norm(np.r_[np.array(r['xyA'])-np.array(r['xyB']),r['zA']-r['zB']]) for r in P1 if r['q']==-0.16])*100
        xy=np.array([np.linalg.norm(np.array(r['xyA'])-np.array(r['xyB'])) for r in P1 if r['q']==-0.16])*100
        dz=np.abs(np.array([r['zA']-r['zB'] for r in P1 if r['q']==-0.16]))*100
        OUT[f'dependency_signal_px|{H}|{cn}']=dict(cm_per_px=round(float(cpp),3), final_diff_3d_px_p10_50_90=pct(fin/cpp,(10,50,90)), final_diff_xy_px_p10_50_90=pct(xy/cpp,(10,50,90)), final_height_diff_px_p10_50_90=pct(dz/cpp,(10,50,90)))
json.dump(OUT,open('p2.json','w'),indent=1)
for k in OUT:
    if k.startswith('block|') or k.startswith('drawer|'): print(k, {a:b for a,b in OUT[k].items() if a!='n'})
for k in OUT:
    if k.startswith('dependency'): print(k, OUT[k])
