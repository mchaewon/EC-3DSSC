#!/usr/bin/env python3
"""Raw-event characterization of SemanticKITTI-E (thesis Sections 3.1-3.3).

Uses the raw event stream (x, y, t, p) only (no voxel grids, no learned models), on the cam0 event grid
(352 x 1216), with a common 50 ms window centred on the reference image time (25 / 100 ms are kept as
sensitivity results in the CSV files).

  A (Section 3.2, Figure 3.1 lower panels): active-pixel fraction (Eq. 6) and event rate (Eq. 7) per
    within-frame quintile of the log-intensity gradient |grad L| (Eq. 8), every 10th frame of all sequences.
  B (Section 3.3, Figure 3.2): event rate at pixels with a static LiDAR label and valid stereo depth, per depth
    interval (1-5, 5-10, 10-20, 20-30, 30-50, 50-80 m) and camera-translation group (Eq. 9; threshold =
    median translation speed of the training frames, also applied to the validation set).
  Table 3.1: frame counts and valid pixel-seconds of A and B.
  C (supplementary): moving vs static LiDAR pixels matched within frame x depth x gradient strata.

Inputs: events/{seq}/image_0/*.npy (raw events), sequences/{seq}/{image_0,poses.txt,times.txt},
depth_p0ev/ and moving_masks_v1_p0ev/ (prepare_p0ev.py).
Outputs: {out}/csv/*.csv, {out}/figures/*.{png,pdf}, {out}/tables/table_3_1.{csv,tex}.

Usage (from the repository root):
  python tools/analysis/event_characteristics/analyze_raw_events.py --mode full --workers 4 \
      --dataset_root dataset/semantickitti --out outputs/event_characteristics
  (--mode pilot runs the input checks only; --mode render redraws the figures from existing CSV files)
"""
import argparse, csv, json, math, os, time
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT='dataset/semantickitti'
HERE='outputs/event_characteristics'
CSV=os.path.join(HERE,'csv'); FIG=os.path.join(HERE,'figures'); TAB=os.path.join(HERE,'tables')

def set_paths(root,out):
    global ROOT,HERE,CSV,FIG,TAB
    ROOT=os.path.abspath(root); HERE=os.path.abspath(out)
    CSV=os.path.join(HERE,'csv'); FIG=os.path.join(HERE,'figures'); TAB=os.path.join(HERE,'tables')
TRAIN=['00','01','02','03','04','05','06','07','09','10']; VAL='08'; ALL=TRAIN+[VAL]
H,W=352,1216; NPX=H*W; MAIN_NS=50_000_000; SENS_NS=(25_000_000,100_000_000)
DEPTH_EDGES=np.array([1,5,10,20,30,50,80],float); DEPTH_NAMES=['1-5','5-10','10-20','20-30','30-50','50-80']
GRAD_BINS=5; MIN_STRATUM=20

def ensure():
    for p in (HERE,CSV,FIG,TAB): os.makedirs(p,exist_ok=True)

def pth(seq,f):
    q=f'{f:06d}'
    return dict(raw=f'{ROOT}/events/{seq}/image_0/{q}.npy', image=f'{ROOT}/sequences/{seq}/image_0/{q}.png',
                mask=f'{ROOT}/moving_masks_v1_p0ev/{seq}/{q}.npy', depth=f'{ROOT}/depth_p0ev/sequences/{seq}/{q}.npy',
                lidar=f'{ROOT}/sequences/{seq}/velodyne/{q}.bin')

def poses(seq):
    a=np.loadtxt(f'{ROOT}/sequences/{seq}/poses.txt').reshape(-1,3,4)
    T=np.tile(np.eye(4),(len(a),1,1)); T[:,:3,:]=a; return T

def motion_arrays(seq):
    T=poses(seq); tt=np.loadtxt(f'{ROOT}/sequences/{seq}/times.txt'); n=len(T)
    trans=np.full(n,np.nan); rot=np.full(n,np.nan); dt=np.full(n,np.nan)
    for f in range(1,n):
        d=max(tt[f]-tt[f-1],1e-9); R=np.linalg.inv(T[f-1])@T[f]
        trans[f]=np.linalg.norm(R[:3,3])/d; rot[f]=math.degrees(math.acos(np.clip((np.trace(R[:3,:3])-1)/2,-1,1)))/d; dt[f]=d
    return trans,rot,dt

def plans():
    # A: fixed stride 10 over every sequence. B/C: independently discovered intersection of mask/depth/raw.
    A=[]; BC=[]
    for s in ALL:
        n=len(np.loadtxt(f'{ROOT}/sequences/{s}/times.txt'))
        A += [(s,f) for f in range(0,n,10) if os.path.exists(pth(s,f)['raw'])]
        md=f'{ROOT}/moving_masks_v1_p0ev/{s}'
        if os.path.isdir(md):
            for z in sorted(os.listdir(md)):
                if not z.endswith('.npy'): continue
                f=int(z[:-4]); p=pth(s,f)
                if all(os.path.exists(p[k]) for k in ('raw','mask','depth')): BC.append((s,f))
    return A,BC

def write_manifest(A,BC):
    aset=set(A); bset=set(BC); rows=[]
    for s in ALL:
        times=np.loadtxt(f'{ROOT}/sequences/{s}/times.txt'); trans,rot,dt=motion_arrays(s)
        for f,t in enumerate(times):
            p=pth(s,f); rows.append(dict(seq=s,fid=f'{f:06d}',split='validation' if s==VAL else 'train',reference_time_s=f'{t:.9f}',
                raw_path=p['raw'],raw_available=int(os.path.exists(p['raw'])),time_unit='ns',polarity_encoding='-1/+1',
                nominal_window='file ~= t_f +/-52ms; analysis t_f +/-25ms',image_p0_path=p['image'],image_available=int(os.path.exists(p['image'])),
                pose_available=1,translation_mps='' if not np.isfinite(trans[f]) else trans[f],rotation_degps='' if not np.isfinite(rot[f]) else rot[f],
                pose_dt_s='' if not np.isfinite(dt[f]) else dt[f],depth_path=p['depth'],depth_available=int(os.path.exists(p['depth'])),
                lidar_path=p['lidar'],lidar_available=int(os.path.exists(p['lidar'])),mask_path=p['mask'],mask_available=int(os.path.exists(p['mask'])),
                analysis_A=int((s,f) in aset),analysis_BC=int((s,f) in bset)))
    write_csv(os.path.join(CSV,'manifest.csv'),rows)
    meta=dict(raw_columns=['x','y','t','p'],time_unit='nanoseconds relative to sequence start',polarity=[-1,1],
      file_window='approximately t_f-52 ms to t_f+52 ms; adjacent files have no material overlap',analysis_window='[t_f-25 ms,t_f+25 ms), exactly 0.05 s',
      image_alignment='P0/image_0 full original image resized to 352x1216 with INTER_AREA',
      depth='depth_p0ev: stereo-derived image_2 depth forward-warped to P0 event grid; nearest z-buffer winner; 0 invalid',
      lidar_mask='moving_masks_v1_p0ev: P0 projection, -1 unannotated, 0 static, 1 moving; moving wins collisions; no z-buffer',
      analysis_A_sampling='fixed every 10th frame, independently enumerated',analysis_BC_sampling='all discovered raw+P0 mask+P0 depth intersections')
    meta['simulator_provenance']='No simulator source or interpolation documentation was found in this project; discrete timestamp grids are reported as a limitation rather than reverse-engineered as a generation rule.'
    json.dump(meta,open(os.path.join(CSV,'manifest_metadata.json'),'w'),indent=2)
    return rows

def write_csv(path,rows,fields=None):
    if not rows: return
    if fields is None:
        fields=[]
        for r in rows:
            for k in r:
                if k not in fields: fields.append(k)
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def load_base(seq,f,windows=(MAIN_NS,)):
    p=pth(seq,f); e=np.load(p['raw']); x=e[:,0].astype(np.int32); y=e[:,1].astype(np.int32); t=e[:,2].astype(np.int64); pol=e[:,3]
    times=np.loadtxt(f'{ROOT}/sequences/{seq}/times.txt'); tf=int(round(times[f]*1e9)); spatial=(x>=0)&(x<W)&(y>=0)&(y<H)
    out=dict(raw_n=len(e),spatial_n=int(spatial.sum()),tmin=int(t.min()),tmax=int(t.max()),tf=tf,pol_values=np.unique(pol).astype(int).tolist())
    for ns in windows:
        q=spatial&(t>=tf-ns//2)&(t<tf+ns//2); pix=y[q]*W+x[q]
        out[ns]=(np.bincount(pix,minlength=NPX).astype(np.int32),int((pol[q]>0).sum()),int((pol[q]<0).sum()))
    return out

def grad_map(seq,f):
    g=cv2.imread(pth(seq,f)['image'],cv2.IMREAD_GRAYSCALE); g=cv2.resize(g,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)
    z=np.log1p(g); return np.hypot(cv2.Sobel(z,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(z,cv2.CV_32F,0,1,ksize=3)),g

def quantile_labels(g):
    edges=np.quantile(g,np.linspace(0,1,GRAD_BINS+1)); lab=np.searchsorted(edges[1:-1],g,side='right')
    return lab,edges

def metrics(c,mask,dur):
    c=c.reshape(-1); mask=mask.reshape(-1)
    n=int(mask.sum()); ev=int(c[mask].sum(dtype=np.int64)); act=int((c[mask]>0).sum())
    return n,ev,act,(act/n if n else np.nan),(ev/(n*dur) if n else np.nan)

def job_A(a):
    s,f=a
    try:
        b=load_base(s,f,(MAIN_NS,)+SENS_NS); g,_=grad_map(s,f); q,ed=quantile_labels(g); rows=[]
        for ns in (MAIN_NS,)+SENS_NS:
            c,on,off=b[ns]; dur=ns/1e9
            for k in range(GRAD_BINS):
                n,e,ac,af,rate=metrics(c,q==k,dur); rows.append(dict(seq=s,fid=f,window_ms=ns/1e6,grad_bin=k+1,grad_lo=ed[k],grad_hi=ed[k+1],n_pixels=n,n_events=e,n_active=ac,active_fraction=af,event_rate=rate,on=on,off=off))
        return dict(ok=1,seq=s,fid=f,tmin_ms=(b['tmin']-b['tf'])/1e6,tmax_ms=(b['tmax']-b['tf'])/1e6,pol=b['pol_values'],rows=rows)
    except Exception as e:return dict(ok=0,seq=s,fid=f,error=f'{type(e).__name__}:{e}')

MOTION={}
def init_motion(m):
    global MOTION; MOTION=m

def job_BC(a):
    s,f=a
    try:
        b=load_base(s,f,(MAIN_NS,)); c,on,off=b[MAIN_NS]; g,_=grad_map(s,f); q,ed=quantile_labels(g)
        m=np.load(pth(s,f)['mask']); d=np.load(pth(s,f)['depth']).astype(np.float32)
        assert m.shape==(H,W) and d.shape==(H,W)
        tr,ro,dt=MOTION[s]; base=dict(seq=s,fid=f,split='validation' if s==VAL else 'train',translation_mps=tr[f],rotation_degps=ro[f],pose_dt_s=dt[f],on=on,off=off)
        brows=[]; cstr=[]
        for bi,name in enumerate(DEPTH_NAMES):
            z=(d>=DEPTH_EDGES[bi])&(d<DEPTH_EDGES[bi+1])&(m==0)
            n,e,ac,af,rate=metrics(c,z,MAIN_NS/1e9); brows.append(dict(**base,depth_bin=name,n_pixels=n,n_events=e,n_active=ac,active_fraction=af,event_rate=rate))
        for bi,name in enumerate(DEPTH_NAMES):
            dz=(d>=DEPTH_EDGES[bi])&(d<DEPTH_EDGES[bi+1])
            for gi in range(GRAD_BINS):
                common=dz&(q==gi); sm=common&(m==0); mm=common&(m==1)
                ns,es,as_,afs,rs=metrics(c,sm,MAIN_NS/1e9); nm,em,am,afm,rm=metrics(c,mm,MAIN_NS/1e9)
                cstr.append(dict(**base,depth_bin=name,grad_bin=gi+1,static_pixels=ns,static_events=es,static_active=as_,static_af=afs,static_rate=rs,moving_pixels=nm,moving_events=em,moving_active=am,moving_af=afm,moving_rate=rm,eligible=int(ns>=MIN_STRATUM and nm>=MIN_STRATUM)))
        return dict(ok=1,seq=s,fid=f,b=brows,c=cstr,mask_static=int((m==0).sum()),mask_moving=int((m==1).sum()))
    except Exception as e:return dict(ok=0,seq=s,fid=f,error=f'{type(e).__name__}:{e}')

def pool_rows(rows,keys,dur=.05):
    a=defaultdict(lambda:[0,0,0,set(),set()])
    for r in rows:
        k=tuple(r[x] for x in keys); v=a[k]; v[0]+=int(r['n_pixels']);v[1]+=int(r['n_events']);v[2]+=int(r['n_active']);v[3].add(r['fid']);v[4].add(r['seq'])
    out=[]
    for k,v in sorted(a.items()):
        n,e,ac,fs,ss=v; z=dict(zip(keys,k)); z.update(n_pixels=n,n_events=e,n_active=ac,active_fraction=ac/n if n else '',event_rate=e/(n*dur) if n else '',n_frames=len(fs),n_sequences=len(ss));out.append(z)
    return out

def run_pilot(A,BC):
    chosen=[('00',A[[s for s,f in A].index('00')][1]),('04',A[[s for s,f in A].index('04')][1]),('08',A[[s for s,f in A].index('08')][1])]
    # Prefer visible non-initial frames.
    chosen=[('00',100),('04',100),('08',100)]
    out=[]
    for s,f in chosen:
        b=load_base(s,f,(MAIN_NS,)); c,on,off=b[MAIN_NS]; g,img=grad_map(s,f)
        q=(c.reshape(H,W)>0); yy,xx=np.where(q)
        fig,ax=plt.subplots(figsize=(13,4));ax.imshow(img,cmap='gray',vmin=0,vmax=255); pos=np.load(pth(s,f)['raw']);tf=b['tf']; win=(pos[:,2]>=tf-MAIN_NS//2)&(pos[:,2]<tf+MAIN_NS//2); z=pos[win]; step=max(1,len(z)//70000)
        zp=z[::step]; ax.scatter(zp[zp[:,3]>0,0],zp[zp[:,3]>0,1],s=.15,c='#ef3b2c',alpha=.45,label='ON');ax.scatter(zp[zp[:,3]<0,0],zp[zp[:,3]<0,1],s=.15,c='#238bff',alpha=.45,label='OFF');ax.legend(markerscale=8);ax.axis('off');ax.set_title(f'Pilot alignment seq {s} frame {f:06d}, 50 ms: ON {on:,}, OFF {off:,}')
        fn=f'pilot_overlay_{s}_{f:06d}.png';fig.savefig(os.path.join(FIG,fn),dpi=160,bbox_inches='tight');plt.close(fig)
        out.append(dict(seq=s,fid=f,raw_shape=list(np.load(pth(s,f)['raw'],mmap_mode='r').shape),polarity=b['pol_values'],tmin_ms=(b['tmin']-b['tf'])/1e6,tmax_ms=(b['tmax']-b['tf'])/1e6,on=on,off=off,active=int(q.sum()),overlay=fn,passed=bool(b['pol_values']==[-1,1] and b['tmin']<b['tf']<b['tmax'])))
    res=dict(passed=all(x['passed'] for x in out),frames=out,window_ms=50,alignment='P0 image full resize to event grid; visual ON/OFF overlay')
    json.dump(res,open(os.path.join(CSV,'pilot_checks.json'),'w'),indent=2);return res

def aggregate_C(strata,frame_info):
    # Sequence-level matched estimand. Moving pixels are the common stratum weights.
    out=[]; detail=[]
    for s in ALL:
        ss=[r for r in strata if r['seq']==s]; eligible=[r for r in ss if r['eligible']]
        frames=sorted({r['fid'] for r in eligible}); fset=set(frames)
        # Before: same comparable frames, all labeled pixels.
        same=[r for r in ss if r['fid'] in fset]
        sums=lambda reg,rr:(sum(r[f'{reg}_pixels'] for r in rr),sum(r[f'{reg}_events'] for r in rr),sum(r[f'{reg}_active'] for r in rr))
        ns,es,as_=sums('static',same); nm,em,am=sums('moving',same)
        brs=es/(ns*.05) if ns else np.nan;brm=em/(nm*.05) if nm else np.nan;bafs=as_/ns if ns else np.nan;bafm=am/nm if nm else np.nan
        # Matched static: within each eligible stratum, static means weighted by moving pixels.
        w=sum(r['moving_pixels'] for r in eligible)
        mr_m=sum(r['moving_events'] for r in eligible)/(w*.05) if w else np.nan
        maf_m=sum(r['moving_active'] for r in eligible)/w if w else np.nan
        mr_s=sum(r['static_rate']*r['moving_pixels'] for r in eligible)/w if w else np.nan
        maf_s=sum(r['static_af']*r['moving_pixels'] for r in eligible)/w if w else np.nan
        total_mov=sum(r['moving_pixels'] for r in ss); kept=sum(r['moving_pixels'] for r in eligible); static_raw=sum(r['static_pixels'] for r in eligible)
        out.append(dict(seq=s,split='validation' if s==VAL else 'train',comparable_frames=len(frames),eligible_strata=len(eligible),moving_pixels_total=total_mov,moving_pixels_matched=kept,static_pixels_in_matched_strata=static_raw,moving_pixel_fraction_in_matched_strata=kept/(kept+static_raw) if kept+static_raw else '',excluded_moving_fraction=1-kept/total_mov if total_mov else '',before_static_rate=brs,before_moving_rate=brm,before_rate_diff=brm-brs,before_rate_ratio=brm/brs if brs else '',matched_static_rate=mr_s,matched_moving_rate=mr_m,matched_rate_diff=mr_m-mr_s,matched_rate_ratio=mr_m/mr_s if mr_s else '',before_af_diff=bafm-bafs,matched_af_diff=maf_m-maf_s))
        detail += [r for r in eligible]
    return out,detail

def render(Arows,Brows,Cseq,strata,contact_rows,motion_threshold,rot_threshold):
    # Figure 3.1 right, regenerated from sequence pooled CSV.
    ar=[r for r in Arows if float(r['window_ms'])==50.0]
    seqA=pool_rows(ar,['seq','grad_bin'])
    write_csv(os.path.join(CSV,'analysis_A_sequence.csv'),seqA)
    fig,axs=plt.subplots(1,2,figsize=(10.5,3.8),constrained_layout=True)
    for s in ALL:
        rr=[r for r in seqA if r['seq']==s]; col='#d62728' if s==VAL else '#4c78a8'; alpha=1 if s==VAL else .35
        axs[0].plot([r['grad_bin'] for r in rr],[float(r['active_fraction']) for r in rr],'-o',ms=3,color=col,alpha=alpha,label='seq 08' if s==VAL else None)
        axs[1].plot([r['grad_bin'] for r in rr],[float(r['event_rate']) for r in rr],'-o',ms=3,color=col,alpha=alpha,label='seq 08' if s==VAL else None)
    axs[0].set(ylabel='Active-pixel fraction',xlabel='Within-frame log-gradient quantile');axs[1].set(ylabel='Events pixel$^{-1}$ s$^{-1}$',xlabel='Within-frame log-gradient quantile');axs[1].legend(frameon=False);[a.grid(alpha=.2) for a in axs]
    savefig(fig,'figure_3_1_right')
    # Figure 3.2 right from pooled B rows.
    use=[r for r in Brows if r['motion_group'] in ('low translation','high translation')]
    pb=pool_rows(use,['split','motion_group','depth_bin']);write_csv(os.path.join(CSV,'analysis_B_pooled.csv'),pb)
    write_csv(os.path.join(CSV,'analysis_B_sequence_motion_depth.csv'),pool_rows(use,['seq','motion_group','depth_bin']))
    # Static-pixel sensitivity: gradient strata and removal of high-rotation frames.
    sens=[]
    for r in strata:
        if not isinstance(r.get('translation_mps'),(int,float)) or not np.isfinite(r['translation_mps']): continue
        sens.append(dict(seq=r['seq'],split=r['split'],fid=r['fid'],motion_group='low translation' if r['translation_mps']<motion_threshold else 'high translation',depth_bin=r['depth_bin'],grad_bin=r['grad_bin'],rotation_kept=int(r['rotation_degps']<=rot_threshold),n_pixels=r['static_pixels'],n_events=r['static_events'],n_active=r['static_active']))
    write_csv(os.path.join(CSV,'analysis_B_gradient_sensitivity.csv'),pool_rows(sens,['split','motion_group','depth_bin','grad_bin']))
    write_csv(os.path.join(CSV,'analysis_B_rotation_sensitivity.csv'),pool_rows([r for r in sens if r['rotation_kept']],['split','motion_group','depth_bin']))
    # Frames with both below-median translation and rotation, for moving-case availability audit.
    tr=[r['translation_mps'] for r in strata if r['split']=='train' and isinstance(r.get('translation_mps'),(int,float)) and np.isfinite(r['translation_mps'])]
    rr=[r['rotation_degps'] for r in strata if r['split']=='train' and isinstance(r.get('rotation_degps'),(int,float)) and np.isfinite(r['rotation_degps'])]
    rt=float(np.median(rr)); low=defaultdict(int)
    for r in strata:
        if isinstance(r.get('translation_mps'),(int,float)) and isinstance(r.get('rotation_degps'),(int,float)) and r['translation_mps']<motion_threshold and r['rotation_degps']<rt: low[(r['seq'],r['fid'],r['translation_mps'],r['rotation_degps'])]+=r['moving_pixels']
    write_csv(os.path.join(CSV,'low_translation_rotation_moving_cases.csv'),[dict(seq=k[0],fid=k[1],translation_mps=k[2],rotation_degps=k[3],moving_pixels=v,sufficient=int(v>=100)) for k,v in sorted(low.items()) if v>0])
    fig,ax=plt.subplots(figsize=(6.7,4.2));x=np.arange(6)
    for split,ls in (('train','-'),('validation','--')):
      for grp,col in (('low translation','#2c7bb6'),('high translation','#d7191c')):
        rr=[r for r in pb if r['split']==split and r['motion_group']==grp]; mp={r['depth_bin']:r for r in rr}; y=[float(mp[b]['event_rate']) if b in mp and mp[b]['event_rate']!='' else np.nan for b in DEPTH_NAMES]
        ax.plot(x,y,ls,marker='o',color=col,alpha=1 if split=='train' else .65,label=f'{grp}, {split}')
    ax.set_xticks(x,DEPTH_NAMES);ax.set(xlabel='Depth (m)',ylabel='Static-region events pixel$^{-1}$ s$^{-1}$');ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8);savefig(fig,'figure_3_2_right')
    # Figure 3.3 right.
    fig,ax=plt.subplots(figsize=(7,5)); order=[r for r in Cseq if r['matched_rate_diff']!='' and np.isfinite(float(r['matched_rate_diff']))]
    for i,r in enumerate(order):
        c='#d62728' if r['seq']==VAL else '#4c78a8';a=float(r['before_rate_diff']);b=float(r['matched_rate_diff']);ax.plot([a,b],[i,i],color=c,alpha=.5);ax.scatter(a,i,facecolors='none',edgecolors=c,label='unmatched' if i==0 else None);ax.scatter(b,i,color=c,label='matched' if i==0 else None)
    ax.axvline(0,color='k',lw=1);ax.set_yticks(range(len(order)),[r['seq'] for r in order]);ax.set_xlabel('Moving $-$ static event rate (events pixel$^{-1}$ s$^{-1}$)');ax.set_ylabel('Sequence');ax.legend(frameon=False);ax.grid(axis='x',alpha=.2);savefig(fig,'figure_3_3_right')

def savefig(fig,name):
    os.makedirs(os.path.dirname(os.path.join(FIG,name)) or FIG,exist_ok=True)
    fig.savefig(os.path.join(FIG,name+'.png'),dpi=200,bbox_inches='tight');fig.savefig(os.path.join(FIG,name+'.pdf'),bbox_inches='tight');plt.close(fig)

def qualitative(Arows,BCrows,motion_threshold):
    # Deterministic representatives: A edge visibility across >=3 train sequences; B same seq low/high; C most moving points.
    repsA=[('00',100),('04',100),('05',100)]
    # Determine B same sequence with both groups and many static points.
    candidates=[]
    by=defaultdict(list)
    for r in BCrows: by[(r['seq'],r['fid'])].append(r)
    for (s,f),rr in by.items():
        v=rr[0]['translation_mps']
        if s in TRAIN and isinstance(v,(int,float)) and np.isfinite(v): candidates.append((s,f,v,sum(x['n_pixels'] for x in rr)))
    bs=None
    for s in TRAIN:
        lo=sorted([x for x in candidates if x[0]==s and x[2]<motion_threshold],key=lambda x:-x[3]);hi=sorted([x for x in candidates if x[0]==s and x[2]>=motion_threshold],key=lambda x:-x[3])
        if lo and hi: bs=(lo[0],hi[0]);break
    cm=[]
    for s in TRAIN:
        fs=[]
        md=f'{ROOT}/moving_masks_v1_p0ev/{s}'
        for z in os.listdir(md):
            f=int(z[:-4]);n=int((np.load(os.path.join(md,z))==1).sum());fs.append((n,f))
        if fs: cm.append((max(fs)[0],s,max(fs)[1]))
    creps=sorted(cm,reverse=True)[:3]
    # Composite left panels with unified colors and 50 ms window.
    make_overlay_grid(repsA,'figure_3_1_left','Reference images and raw ON/OFF events near brightness boundaries')
    if bs: make_overlay_grid([(bs[0][0],bs[0][1]),(bs[1][0],bs[1][1])],'figure_3_2_left',f'Static backgrounds: low/high translation (threshold {motion_threshold:.2f} m/s)')
    make_overlay_grid([(s,f) for n,s,f in creps],'figure_3_3_left','Moving/static LiDAR samples over raw ON/OFF events',masks=True)
    json.dump(dict(figure_3_1=repsA,figure_3_2=bs,figure_3_3=[(s,f,n) for n,s,f in creps],selection='deterministic visibility/static support/moving-count criteria'),open(os.path.join(CSV,'representative_frames.json'),'w'),indent=2)
    return repsA,bs,creps

def make_overlay_grid(reps,name,title,masks=False):
    ncol=3 if (masks or name=='figure_3_2_left') else 4
    fig,axs=plt.subplots(len(reps),ncol,figsize=(5.2*ncol,3.3*len(reps)),squeeze=False,constrained_layout=True)
    for i,(s,f) in enumerate(reps):
        b=load_base(s,f,(MAIN_NS,));gm,img=grad_map(s,f);e=np.load(pth(s,f)['raw']);tf=b['tf'];z=e[(e[:,2]>=tf-MAIN_NS//2)&(e[:,2]<tf+MAIN_NS//2)];step=max(1,len(z)//50000);z=z[::step]
        tr,ro,_=motion_arrays(s); mov=int((np.load(pth(s,f)['mask'])==1).sum()) if os.path.exists(pth(s,f)['mask']) else 0
        axs[i,0].imshow(img,cmap='gray');axs[i,0].set_title(f'seq {s}, frame {f:06d}, $t_f$={tf/1e9:.3f}s\n$v$={tr[f]:.2f}m/s, $\omega$={ro[f]:.2f}deg/s, moving={mov}')
        axs[i,1].imshow(img,cmap='gray');axs[i,1].scatter(z[z[:,3]>0,0],z[z[:,3]>0,1],s=.15,c='#ef3b2c',alpha=.5,label='ON');axs[i,1].scatter(z[z[:,3]<0,0],z[z[:,3]<0,1],s=.15,c='#238bff',alpha=.5,label='OFF')
        if masks and os.path.exists(pth(s,f)['mask']):
            m=np.load(pth(s,f)['mask']);ys,xs=np.where(m==0);st=max(1,len(xs)//12000);axs[i,1].scatter(xs[::st],ys[::st],s=.2,c='#00e5ff',alpha=.35,label='static LiDAR');ym,xm=np.where(m==1);axs[i,1].scatter(xm,ym,s=4,c='#ffe600',label='moving LiDAR')
        axs[i,1].legend(loc='lower right',markerscale=5,fontsize=7)
        # Question-specific same-coordinate zooms.
        if masks:
            m=np.load(pth(s,f)['mask']); yy,xx=np.where(m==1); cy=int(np.median(yy)) if len(yy) else H//2;cx=int(np.median(xx)) if len(xx) else W//2; centers=[(cy,cx)]
        elif name=='figure_3_2_left': centers=[(int(H*.68),W//2)]
        else:
            sm=cv2.blur(gm,(31,31)); margin=np.zeros_like(sm,dtype=bool);margin[50:-50,100:-100]=1; hi=np.argmax(np.where(margin,sm,-1)); lo=np.argmin(np.where(margin,sm,np.inf)); centers=[np.unravel_index(hi,sm.shape),np.unravel_index(lo,sm.shape)]
        for jj,(cy,cx) in enumerate(centers,start=2):
            y0=max(0,min(H-120,cy-60));x0=max(0,min(W-240,cx-120));ax=axs[i,jj];ax.imshow(img[y0:y0+120,x0:x0+240],cmap='gray'); zz=z[(z[:,0]>=x0)&(z[:,0]<x0+240)&(z[:,1]>=y0)&(z[:,1]<y0+120)];ax.scatter(zz[zz[:,3]>0,0]-x0,zz[zz[:,3]>0,1]-y0,s=.5,c='#ef3b2c',alpha=.65);ax.scatter(zz[zz[:,3]<0,0]-x0,zz[zz[:,3]<0,1]-y0,s=.5,c='#238bff',alpha=.65);ax.set_title(('Moving-object ROI' if masks else ('Static-background ROI' if name=='figure_3_2_left' else ('High-gradient ROI' if jj==2 else 'Low-gradient ROI')))+f' [{x0}:{x0+240},{y0}:{y0+120}]')
            # Editable per-panel outputs.
            pf,pa=plt.subplots(figsize=(4.8,2.4));pa.imshow(img[y0:y0+120,x0:x0+240],cmap='gray');pa.scatter(zz[zz[:,3]>0,0]-x0,zz[zz[:,3]>0,1]-y0,s=.7,c='#ef3b2c',alpha=.65);pa.scatter(zz[zz[:,3]<0,0]-x0,zz[zz[:,3]<0,1]-y0,s=.7,c='#238bff',alpha=.65);pa.axis('off');pf.tight_layout();savefig(pf,f'panels/{name}_{s}_{f:06d}_roi{jj-1}')
        [a.axis('off') for a in axs[i]]
    fig.suptitle(title+'; centered 50 ms window');savefig(fig,name)

def contact_sheet(BC):
    rows=[]
    for s in TRAIN:
        fs=sorted(f for ss,f in BC if ss==s); pick=[fs[i] for i in np.linspace(0,len(fs)-1,min(6,len(fs))).astype(int)]
        tr,ro,dt=motion_arrays(s)
        for f in pick: rows.append(dict(seq=s,fid=f,reference_time_s=np.loadtxt(f'{ROOT}/sequences/{s}/times.txt')[f],translation_mps=tr[f],rotation_degps=ro[f],moving_pixels=int((np.load(pth(s,f)['mask'])==1).sum())))
    write_csv(os.path.join(CSV,'contact_sheet_frames.csv'),rows)
    fig,axs=plt.subplots(len(TRAIN),6,figsize=(18,2.15*len(TRAIN)),squeeze=False)
    for i,s in enumerate(TRAIN):
        rr=[r for r in rows if r['seq']==s]
        for j in range(6):
            ax=axs[i,j]
            if j<len(rr):
                r=rr[j];_,im=grad_map(s,r['fid']);ax.imshow(im,cmap='gray');ax.set_title(f"{s}/{r['fid']:06d}\n{r['translation_mps']:.1f}m/s, mov {r['moving_pixels']}",fontsize=7)
            ax.axis('off')
    fig.tight_layout();savefig(fig,'train_contact_sheet');return rows

def table_and_text(A,BC,Arows,Brows,Cseq,reps,thresholds,failA,failBC):
    # Independent actual counts per analysis.
    def summary(label,rows,pixels_key):
        tr=[r for r in rows if r.get('split',('validation' if r['seq']==VAL else 'train'))=='train'];va=[r for r in rows if r.get('split',('validation' if r['seq']==VAL else 'train'))=='validation'];return dict(analysis=label,train_sequences=len({r['seq'] for r in tr}),train_frames=len({(r['seq'],r['fid']) for r in tr}),seq08_frames=len({r['fid'] for r in va}),valid_exposure=sum(float(r[pixels_key])*.05 for r in rows),exposure_unit='pixel-seconds')
    As=pool_rows([r for r in Arows if r['window_ms']==50.0],['seq','fid']);trows=[summary('A: spatial gradients',As,'n_pixels'),summary('B: static camera motion',Brows,'n_pixels')]
    crows=[]
    for r in Cseq:
        crows.append(dict(seq=r['seq'],fid=r['seq'],split=r['split'],n_pixels=r['moving_pixels_matched']))
    trows.append(dict(analysis='C: moving locations (matched)',train_sequences=len([r for r in Cseq if r['split']=='train' and r['comparable_frames']>0]),train_frames=sum(r['comparable_frames'] for r in Cseq if r['split']=='train'),seq08_frames=next(r['comparable_frames'] for r in Cseq if r['seq']=='08'),valid_exposure=sum(r['moving_pixels_matched']*.05 for r in Cseq),exposure_unit='moving pixel-seconds',moving_pixel_fraction=sum(r['moving_pixels_matched'] for r in Cseq)/(sum(r['moving_pixels_matched'] for r in Cseq)+sum(r['static_pixels_in_matched_strata'] for r in Cseq)),matched_moving_retention=sum(r['moving_pixels_matched'] for r in Cseq)/sum(r['moving_pixels_total'] for r in Cseq)))
    write_csv(os.path.join(TAB,'table_3_1.csv'),trows)
    with open(os.path.join(TAB,'table_3_1.tex'),'w') as f:
        f.write('\\begin{tabular}{lrrrr}\n\\toprule\nAnalysis & Train seq. & Train frames & Seq. 08 frames & Valid exposure \\\\\n\\midrule\n')
        for r in trows:f.write(f"{r['analysis']} & {r['train_sequences']} & {r['train_frames']} & {r['seq08_frames']} & {r['valid_exposure']:.1f} {r['exposure_unit']} \\\\\n")
        f.write('\\bottomrule\n\\end{tabular}\n')
    # Overwrite with the publication version that also records C's matched moving-pixel fraction.
    with open(os.path.join(TAB,'table_3_1.tex'),'w') as f:
        f.write('\\begin{tabular}{lrrrrr}\n\\toprule\n')
        f.write('Analysis & Train seq. & Train frames & Seq. 08 frames & Valid exposure & Moving frac. \\\\\n+\\midrule\n')
        for r in trows:
            mf='--' if 'moving_pixel_fraction' not in r else f"{100*r['moving_pixel_fraction']:.3f}\\%"
            f.write(f"{r['analysis']} & {r['train_sequences']} & {r['train_frames']} & {r['seq08_frames']} & {r['valid_exposure']:.1f} {r['exposure_unit']} & {mf} \\\\\n+")
        f.write('\\bottomrule\n\\end{tabular}\n')
    tp=os.path.join(TAB,'table_3_1.tex')
    cleaned=open(tp).read().replace('\n+','\n')
    open(tp,'w').write(cleaned)

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);ap.add_argument('--mode',choices=['pilot','full','render'],required=True);ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--dataset_root',default='dataset/semantickitti');ap.add_argument('--out',default='outputs/event_characteristics');a=ap.parse_args();set_paths(a.dataset_root,a.out);ensure();A,BC=plans();write_manifest(A,BC)
    pil=run_pilot(A,BC);print('pilot',json.dumps(pil,indent=2));
    if a.mode=='pilot':raise SystemExit(0 if pil['passed'] else 2)
    if not pil['passed']:raise SystemExit('pilot failed')
    motion={s:motion_arrays(s) for s in ALL}; train_speed=np.concatenate([motion[s][0][[f for ss,f in BC if ss==s]] for s in TRAIN]);train_rot=np.concatenate([motion[s][1][[f for ss,f in BC if ss==s]] for s in TRAIN]);speed_th=float(np.nanmedian(train_speed));rot_th=float(np.nanpercentile(train_rot,90))
    if a.mode=='full':
        with Pool(a.workers) as p: RA=p.map(job_A,A,chunksize=2)
        failA=[r for r in RA if not r['ok']];Arows=[x for r in RA if r['ok'] for x in r['rows']];write_csv(os.path.join(CSV,'analysis_A_frame_bins.csv'),Arows)
        with Pool(a.workers,initializer=init_motion,initargs=(motion,)) as p: RBC=p.map(job_BC,BC,chunksize=1)
        failBC=[r for r in RBC if not r['ok']];Brows=[x for r in RBC if r['ok'] for x in r['b']];strata=[x for r in RBC if r['ok'] for x in r['c']]
        for r in Brows:
            r['motion_group']='' if not np.isfinite(r['translation_mps']) else ('low translation' if r['translation_mps']<speed_th else 'high translation');r['rotation_kept']=int(np.isfinite(r['rotation_degps']) and r['rotation_degps']<=rot_th)
        write_csv(os.path.join(CSV,'analysis_B_frame_depth.csv'),Brows);write_csv(os.path.join(CSV,'analysis_C_strata.csv'),strata)
        Cseq,Cdetail=aggregate_C(strata,RBC);write_csv(os.path.join(CSV,'analysis_C_sequence.csv'),Cseq);write_csv(os.path.join(CSV,'analysis_C_matched_strata.csv'),Cdetail)
        json.dump(dict(A_failures=failA,BC_failures=failBC,speed_threshold_mps=speed_th,rotation_threshold_degps=rot_th,minimum_pixels_per_region_stratum=MIN_STRATUM),open(os.path.join(CSV,'exclusions_and_thresholds.json'),'w'),indent=2)
    else:
        def read(name):
            rr=list(csv.DictReader(open(os.path.join(CSV,name))));
            for r in rr:
                for k,v in list(r.items()):
                    if k in ('seq','split','depth_bin','motion_group'): continue
                    try:r[k]=float(v) if ('.' in v or 'e' in v.lower()) else int(v)
                    except:pass
            return rr
        Arows=read('analysis_A_frame_bins.csv');Brows=read('analysis_B_frame_depth.csv');strata=read('analysis_C_strata.csv');Cseq,Cdetail=aggregate_C(strata,None);write_csv(os.path.join(CSV,'analysis_C_sequence.csv'),Cseq);write_csv(os.path.join(CSV,'analysis_C_matched_strata.csv'),Cdetail);failA=failBC=[]
    contact=contact_sheet(BC);reps=qualitative(Arows,Brows,speed_th);render(Arows,Brows,Cseq,strata,contact,speed_th,rot_th);table_and_text(A,BC,Arows,Brows,Cseq,reps,(speed_th,rot_th),failA,failBC)
    print(json.dumps(dict(A_frames=len(A),BC_frames=len(BC),speed_threshold_mps=speed_th,rotation_threshold_degps=rot_th,representatives=reps),indent=2,default=str))
if __name__=='__main__':main()
