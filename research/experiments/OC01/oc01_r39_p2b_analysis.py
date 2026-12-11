import pickle, json, numpy as np
exec(open('an2.py').read().split("OUT={}")[0])   # reuse detectors
seeds=[s for s in D if s!=50000]; OUT={}
for H in RES:
  for ci,cn in enumerate(CAM):
    for cond in ('native','recol','seg'):
        ok=[];errs=[];n_mov=0
        for s in seeds:
            fr,bg,dg=D[s][0][H],D[s][1],D[s][2]; prev=None
            for rec in fr:
                sg=rec['seg'][ci]; truth=(sg[...,0]==bg)&(sg[...,1]==5)
                img=rec['native' if cond=='native' else 'recol'][ci]; mk=truth if cond=='seg' else (det_native(img) if cond=='native' else det_recol(img)); c,n=cent(mk)
                tc,tn=cent(truth); cur=(c,tc,rec['pb'][ci])
                if prev is not None and tn>0 and prev[1] is not None:
                    dtrue=np.linalg.norm(tc-prev[1])        # displacement of the visible block (segmentation centroid): the thing the tracker should measure
                    if dtrue>0.5*H/64:
                        n_mov+=1
                        if c is None or prev[0] is None: ok.append(False); errs.append(np.nan)
                        else:
                            e=np.linalg.norm((c-prev[0])-(tc-prev[1])); errs.append(e); ok.append(e<dtrue/3)
                prev=cur
        OUT[f'block_moving_windows|{H}|{cn}|{cond}']=dict(n_moving_windows=n_mov, frac_noise_below_third_of_signal=float(np.mean(ok)) if ok else None, missing_in_moving=float(np.mean([np.isnan(e) for e in errs])) if errs else None,
                                                     err_px_p50_p90=[float(np.nanpercentile(errs,50)),float(np.nanpercentile(errs,90))] if errs else None)
    # drawer configuration (static, long baseline): closed first frame vs maximally opened frame
    d_open=[]; stat=[]
    for s in seeds:
        fr=D[s][0][H]; c0,_=cent(green(fr[0]['native'][ci])); 
        ds=[cent(green(r['native'][ci]))[0] for r in fr]; ys=[np.linalg.norm(c-c0) for c in ds]; d_open.append(max(ys))
    OUT[f'drawer_opening_signal|{H}|{cn}']=dict(max_centroid_shift_px_per_episode=[round(x,2) for x in d_open])
json.dump(OUT,open('p2b.json','w'),indent=1)
for k,v in OUT.items(): print(k,v)
