"""Automated per-level dark-lateral score (tested against the blinded visual read; did not discriminate)."""
import sys, json, numpy as np, pandas as pd
from scipy import ndimage
sys.path.insert(0, __import__('os').path.dirname(__file__))
from mri_phenotype import load_subject, DATA, GROUPS
from joblib import Parallel, delayed
def per_level(f, sid, group):
    s=load_subject(f); seg,lab,t1,t2=s['seg'],s['lab'],s['t1'].astype(float),s['t2'].astype(float)
    xs,ys,zs=np.nonzero(seg); cx,cy=xs.mean(),ys.mean()
    nx,ny,nz=seg.shape
    X=np.arange(nx)[:,None]; Y=np.arange(ny)[None,:]
    lat=(np.abs(X-cx)*1.2>=6)&(np.abs(X-cx)*1.2<=26)&((Y-cy)*1.25>=-30)&((Y-cy)*1.25<=25)
    zr=slice(zs.min(),zs.max()+1)
    ref1=np.percentile(t1[:,:,zr][np.broadcast_to(lat[:,:,None],t1[:,:,zr].shape)&(t1[:,:,zr]>0)],60)
    ref2=np.percentile(t2[:,:,zr][np.broadcast_to(lat[:,:,None],t2[:,:,zr].shape)&(t2[:,:,zr]>0)],60)
    dark=(t1<0.25*ref1)&(t2<0.25*ref2)&(t1>0)&(t2>0)
    dark=ndimage.binary_opening(dark,np.ones((2,2,2)))
    rows=[]
    for L in np.unique(lab[seg]):
        if L<=0 or L>12: continue
        zz=np.unique(np.nonzero((lab==L)&seg)[2])
        m=np.zeros_like(seg); m[:,:,zz]=lat[:,:,None]
        rows.append({'subject':sid,'group':group,'level':int(L),'dark_lateral_fraction':float(dark[m].mean()),'n_slices':len(zz)})
    return rows
jobs=[]
for fn,g in GROUPS.items():
    for f in sorted((DATA/fn).iterdir()):
        if (f/'KMK_seg_T2space.nii').exists(): jobs.append((f,f"{g}_{f.name.split('_')[0]}",g))
out=Parallel(n_jobs=8)(delayed(per_level)(*j) for j in jobs)
pd.DataFrame([r for o in out for r in o]).to_csv(sys.argv[1],index=False)
