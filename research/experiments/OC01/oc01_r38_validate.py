"""Validate image-based object tracking on REAL observations (A_val for drawer, B_val for block) against simulator ground truth."""
import numpy as np, glob, json, sys
D='/private/tmp/claude-501/s/004538793312/scratchpad/up2/data/'
CAMS=[(np.array([0,0.6,1.2]),np.eye(3),50.0),(np.array([0,1.3,0.4]),np.array([[-1,0,0],[0,-0.3162,0.9487],[0,0.9487,0.3162]]),65.0)]
def proj(p,ci):
    pos,R,fov=CAMS[ci]; f=32/np.tan(np.deg2rad(fov)/2); pc=(p-pos)@R; return np.stack([32+f*pc[...,0]/(-pc[...,2]),32-f*pc[...,1]/(-pc[...,2])],-1)
def green(img,ci):  # img (...,64,64,6) uint8
    c=img[...,3*ci:3*ci+3].astype(int); return ((c[...,1]-c[...,0])>25)&((c[...,1]-c[...,2])>10)
def centroid(m):   # m (N,64,64) bool -> (N,2) xy, nan if empty; count
    n=m.sum((1,2)); yy,xx=np.mgrid[0:64,0:64]; cx=(m*xx).sum((1,2))/np.maximum(n,1); cy=(m*yy).sum((1,2))/np.maximum(n,1); c=np.stack([cx,cy],1); c[n==0]=np.nan; return c,n
res={}
# ---- drawer on A_val (real frames), per camera
img=[];pv=[]
for f in sorted(glob.glob(D+'A_val_*.npz')):
    d=np.load(f); img.append(d['img']); pv.append(d['priv'])
img=np.concatenate(img); pv=np.concatenate(pv)
for ci,cam in enumerate(('top','front')):
    c,n=centroid(green(img,ci)); P=proj(pv[:,7:10],ci)
    miss=float((n==0).mean()); ok=n>0
    # displacement over 3 frames (consecutive frames within the concatenation; boundary pairs are a negligible fraction and are included)
    dc=c[3:]-c[:-3]; dp=P[3:]-P[:-3]; k=~np.isnan(dc).any(1)
    mov=np.linalg.norm(dp,axis=1)>0.3
    out={}
    for ax,nm in ((0,'dx'),(1,'dy')):
        a=dc[k,ax]; b=dp[k,ax]; out[nm]=dict(corr=float(np.corrcoef(a,b)[0,1]),slope=float(np.polyfit(b,a,1)[0]),resid_rms_px=float(np.sqrt(np.mean((a-np.polyval(np.polyfit(b,a,1),b))**2))))
    stat=k&~np.pad(mov,(0,0))[:len(k)] if False else None
    # error floor on static drawer: |dc| where true displacement ~0
    st=k&(np.linalg.norm(dp,axis=1)<0.05); out['static_frames_noise_rms_px']=float(np.sqrt(np.nanmean(dc[st]**2))) if st.any() else None
    out['missing_rate']=miss; out['moving_pairs']=int((mov&k).sum()); out['mean_green_px']=float(n[ok].mean())
    res['drawer_'+cam]=out
# ---- block detector on B_val (real frames): dark-red blob vs simulator projection
img=[];pv=[]
for f in sorted(glob.glob(D+'B_val_*.npz')):
    d=np.load(f); img.append(d['img']); pv.append(d['priv'])
img=np.concatenate(img); pv=np.concatenate(pv); rng=np.random.default_rng(0); idx=rng.choice(len(img),3000,replace=False)
for ci,cam in enumerate(('top','front')):
    P=proj(pv[idx,4:7],ci); c=img[idx][...,3*ci:3*ci+3].astype(int); r,g,b=c[...,0],c[...,1],c[...,2]
    # collect colour stats of pixels within 1.5 px of the projected block centre vs all red pixels elsewhere
    yy,xx=np.mgrid[0:64,0:64]; d2=(xx[None]-P[:,0,None,None])**2+(yy[None]-P[:,1,None,None])**2
    near=d2<=2.25; red=(r-g>50)&(r-b>50)
    res['block_'+cam]=dict(frac_frames_block_inside_image=float(((P[:,0]>=0)&(P[:,0]<64)&(P[:,1]>=0)&(P[:,1]<64)).mean()),
        red_frac_in_disc=float((red&near).sum()/near.sum()),
        mean_rgb_near_block=c[near&red].mean(0).round(0).tolist() if (near&red).any() else None,
        mean_rgb_other_red=c[(~near)&red].mean(0).round(0).tolist())
print(json.dumps(res,indent=1))
json.dump(res,open('/private/tmp/claude-501/s/004538793312/scratchpad/r38/val_track.json','w'),indent=1)
