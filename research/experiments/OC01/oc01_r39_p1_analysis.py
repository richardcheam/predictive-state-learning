import json, numpy as np, collections
R=json.load(open('p1.json'))['rows']; tol=-0.001
V=[r for r in R if r['pen_block_closed']>=tol and r['pen_block_q']>=tol and r['hand_diff_max']<0.001]
print('pairs',len(R),'valid (no block-drawer penetration >1mm at t0, identical hand trajectory <1mm):',len(V),' hand diff max over all pairs %.2e m'%max(r['hand_diff_max'] for r in R))
print('first-contact partner (coarse) (config closed / config open):',collections.Counter((r['nameA'],r['nameB']) for r in V).most_common(8))
def fd(r): return np.linalg.norm(np.r_[np.array(r['xyA'])-np.array(r['xyB']),r['zA']-r['zB']])
for q in (-0.04,-0.08,-0.12,-0.16):
    S=[r for r in V if r['q']==q]; f=np.array([fd(r) for r in S]); print(f'q={q}: n={len(S)} final block position diff vs closed: p10 {np.percentile(f,10)*100:.1f} median {np.median(f)*100:.1f} p90 {np.percentile(f,90)*100:.1f} cm; >1cm {np.mean(f>0.01):.2f}; >3cm {np.mean(f>0.03):.2f}')
for rel in ('open_still','open_out(-y)','open_in(+y)','open_+x','drop_low'):
    S=[r for r in V if r['q']==-0.16 and r['release']==rel]; f=np.array([fd(r) for r in S]); print(f'  full open vs closed, {rel:13s}: n={len(S)} final diff median {np.median(f)*100:.1f} cm (p10 {np.percentile(f,10)*100:.1f}); frac >1cm {np.mean(f>0.01):.2f}')
for yo in (-0.2,-0.15,-0.11):
    S=[r for r in V if r['q']==-0.16 and abs(r['yo']-yo)<1e-9]; f=np.array([fd(r) for r in S]); print(f'  full open vs closed, hold y offset {yo}: median {np.median(f)*100:.1f} cm, frac>1cm {np.mean(f>0.01):.2f}')
# rest z classes
def cls(z): return 'floor(z<0.035)' if z<0.035 else 'tray/low(0.035-0.12)' if z<0.12 else 'lid/high(>=0.12)'
print('final-height class, closed config:',collections.Counter(cls(r['zA']) for r in V if r['q']==-0.16))
print('final-height class, full-open config:',collections.Counter(cls(r['zB']) for r in V if r['q']==-0.16))
print('pairs whose class differs (full open vs closed):',np.mean([cls(r['zA'])!=cls(r['zB']) for r in V if r['q']==-0.16]).round(3))
# divergence timing relative to first block contact (any partner) in either config
pre=[];rel=[];frm=[]
for r in V:
    dv=np.array(r['div']); fs=min(x for x in r['sub_first'] if x is not None); fa=(fs-1)//10; lim=fa; pre.append(dv[:lim].max() if lim>0 else 0.0)
    i=np.where(dv>0.01)[0]
    if len(i): frm.append(i[0]+1-2)   # actions since the release command (issued at action index 2 -> effective index 3 -> subtract 3)
    if len(i): rel.append(i[0]-fa)
pre=np.array(pre); print('max divergence before the block touches anything non-gripper: median %.1e, max %.1e m; pairs >1mm: %d/%d'%(np.median(pre),pre.max(),(pre>0.001).sum(),len(V)))
print('actions after release command until divergence >1 cm: p10 %.0f median %.0f p90 %.0f (n=%d, 1 action = 0.025 s)'%(np.percentile(frm,10)-1,np.median(frm)-1,np.percentile(frm,90)-1,len(frm)))
print('actions from first block contact to >1cm divergence: median %.0f p90 %.0f'%(np.median(rel),np.percentile(rel,90)))
# per release-height: shortest horizon from release: use drop_low
for rel_ in ('open_still','drop_low'):
    f=[]
    for r in V:
        if r['release']!=rel_: continue
        i=np.where(np.array(r['div'])>0.01)[0]
        if len(i): f.append(i[0]-3+1)
    print(rel_,'actions after release to >1cm: p10 %.0f median %.0f p90 %.0f'%(np.percentile(f,10),np.median(f),np.percentile(f,90)))
