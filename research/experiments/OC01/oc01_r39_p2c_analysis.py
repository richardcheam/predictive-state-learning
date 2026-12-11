import pickle, json, numpy as np
src=open('an2.py').read().split("# colour calibration")[0]; exec(src)
mu=np.array([100.,0.,0.])
def det_native(img,thr=30): return (np.abs(img.astype(int)-mu).sum(-1)<thr)
def det_recol(img): c=img.astype(int); return (c[...,0]>180)&(c[...,2]>180)&(c[...,1]<90)
R=pickle.load(open('p2c_frames.pkl','rb')); OUT={}
for H in (64,128,256):
  for ci,cn in enumerate(CAM):
    for cond in ('native','recol','seg'):
        vis=0;tot=0;mov=0;miss=0;ok=0;errs=[];sigs=[]
        for key,(out,bg,dg) in R.items():
            fr=out[H][3:]    # after release command
            meas=[]
            for rec in fr:
                sg=rec['seg'][ci]; truth=(sg[...,0]==bg)&(sg[...,1]==5); tc,tn=cent(truth); img=rec['native' if cond=='native' else 'recol'][ci]
                mk=truth if cond=='seg' else (det_native(img) if cond=='native' else det_recol(img)); c,n=cent(mk); meas.append((c,tc,tn)); tot+=1; vis+=tn>0
            for k in range(len(meas)-3):
                (c0,t0_,n0),(c1,t1,n1)=meas[k],meas[k+3]
                if n0==0 or n1==0 or t0_ is None or t1 is None: continue
                dt=np.linalg.norm(t1-t0_)
                if dt>0.5*H/64:
                    mov+=1; sigs.append(dt)
                    if c0 is None or c1 is None: miss+=1; continue
                    e=np.linalg.norm((c1-c0)-(t1-t0_)); errs.append(e); ok+=e<dt/3
        OUT[f'release_windows|{H}|{cn}|{cond}']=dict(frames=tot,visible=round(vis/tot,3),moving_3step_windows=mov,missing=round(miss/max(mov,1),3),frac_noise_below_third_signal=round(ok/max(mov,1),3),
              signal_px_p10_50_90=[round(float(np.percentile(sigs,x)),2) for x in (10,50,90)] if sigs else None,noise_px_p50_p90_p99=[round(float(np.percentile(errs,x)),2) for x in (50,90,99)] if errs else None)
json.dump(OUT,open('p2c.json','w'),indent=1)
for k,v in OUT.items(): print(k,v)
