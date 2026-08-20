import cv2, numpy as np, time
cv2.setNumThreads(16)
t0=time.time()
SH="market-pan"; N=117
R = "/home/banou/dev/cadence/work/shots/%s/f%05d.png"
def loadY(sh,i):
    im = cv2.imread(R%(sh,i), cv2.IMREAD_UNCHANGED).astype(np.float32)
    y = (0.2126*im[...,2] + 0.7152*im[...,1] + 0.0722*im[...,0]) / 257.0
    return cv2.resize(y,(960,540),interpolation=cv2.INTER_AREA)

Y=np.stack([loadY(SH,i) for i in range(N)])
print("loaded %s %s in %.1fs" % (SH, Y.shape, time.time()-t0))

# chained subpixel translation (half res)
win=cv2.createHanningWindow((960,540), cv2.CV_64F)
off=np.zeros((N,2))
for i in range(1,N):
    (dx,dy),resp=cv2.phaseCorrelate(Y[i-1].astype(np.float64),Y[i].astype(np.float64),win)
    off[i]=off[i-1]+(dx,dy)
print("net half-res travel dx=%.2f dy=%.2f  (full res dx=%.1f)"%(off[-1,0],off[-1,1],off[-1,0]*2))

# mosaic geometry: mosaic coord = frame coord - off  (so frame f pixel p maps to p - off[f])
minx,maxx=off[:,0].min(),off[:,0].max(); miny,maxy=off[:,1].min(),off[:,1].max()
MX0=int(np.floor(-maxx)); MY0=int(np.floor(-maxy))
MW=int(np.ceil(960-minx))-MX0; MH=int(np.ceil(540-miny))-MY0
print("mosaic %dx%d  (%.2f frames)"%(MW,MH,MW*MH/(960*540.)))

def warp_into_mosaic(img):
    out=np.full((N,MH,MW),np.nan,np.float32)
    for f in range(N):
        M=np.float32([[1,0,-off[f,0]-MX0],[0,1,-off[f,1]-MY0]])
        w=cv2.warpAffine(img[f],M,(MW,MH),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=np.nan)
        out[f]=w
    return out

# ---- occluder blobs, WORLD LOCKED (fixed mosaic position) ----
src=cv2.imread(R%("long-pan",40),cv2.IMREAD_UNCHANGED).astype(np.float32)
srcY=(0.2126*src[...,2]+0.7152*src[...,1]+0.0722*src[...,0])/257.0
srcY=cv2.resize(srcY,(960,540),interpolation=cv2.INTER_AREA)
PATCH=srcY[200:260,300:360].copy()   # 60x60 half-res = 120x120 full res
print("patch mean %.1f sd %.1f"%(PATCH.mean(),PATCH.std()))

# blob mosaic centres chosen inside the mosaic core
BLOBS=[("always",0.62,1.00),("occ60",0.50,0.60),("occ45",0.38,0.45)]
Ydirty=Y.copy()
blob_boxes={}
for name,fx,cov in BLOBS:
    mcx=int(MX0+fx*MW); mcy=int(MY0+0.5*MH)
    blob_boxes[name]=(mcx,mcy)
    rng=np.random.RandomState(hash(name)%1000)
    for f in range(N):
        fcx=mcx+off[f,0]; fcy=mcy+off[f,1]
        x0=int(round(fcx-30)); y0=int(round(fcy-30))
        if x0<0 or y0<0 or x0+60>960 or y0+60>540: continue
        if rng.rand()>cov: continue
        p=PATCH
        # match local mean so only texture differs (hard case)
        loc=Y[f,y0:y0+60,x0:x0+60]
        Ydirty[f,y0:y0+60,x0:x0+60]=p-p.mean()+loc.mean()
print("composited blobs, %.1fs"%(time.time()-t0))

def blob_mask(name):
    mcx,mcy=blob_boxes[name]
    m=np.zeros((MH,MW),bool)
    m[mcy-MY0-30:mcy-MY0+30, mcx-MX0-30:mcx-MX0+30]=True
    return m

def med_plate(stack):
    return np.nanmedian(stack,axis=0)

def lts_plate(stack, sigma):
    T,H,W=stack.shape
    flat=stack.reshape(T,-1)
    valid=~np.isnan(flat)
    n=valid.sum(0)
    out=np.full(flat.shape[1],np.nan,np.float32)
    srt=np.sort(np.where(valid,flat,np.inf),axis=0)
    for nv in np.unique(n):
        if nv<2: continue
        idx=np.where(n==nv)[0]
        h=max(4,int(np.ceil(0.5*nv))); h=min(h,nv)
        s=srt[:nv,idx]
        rng_=s[h-1:nv,:]-s[0:nv-h+1,:]
        b=np.argmin(rng_,axis=0)
        cols=np.arange(len(idx))
        win_=np.stack([s[b+k,cols] for k in range(h)])
        q1=np.percentile(win_,25,axis=0); q3=np.percentile(win_,75,axis=0)
        sc=np.maximum(0.7413*(q3-q1),sigma)
        cen=np.median(win_,axis=0)
        allv=s
        keep=np.abs(allv-cen)<2.5*sc
        w=keep.astype(np.float32)
        out[idx]=(allv*w).sum(0)/np.maximum(w.sum(0),1)
    return out.reshape(H,W)

SIG=0.32
stack_clean=warp_into_mosaic(Y); stack_dirty=warp_into_mosaic(Ydirty)
nobs=(~np.isnan(stack_clean)).sum(0)
print("stacks built %.1fs  mem %.0fMB"%(time.time()-t0, stack_clean.nbytes/1e6*2))
plate_clean=med_plate(stack_clean)
plate_dirty_med=med_plate(stack_dirty)
plate_dirty_lts=lts_plate(stack_dirty,SIG)
plate_clean_lts=lts_plate(stack_clean,SIG)
print("plates built %.1fs"%(time.time()-t0))

print()
print("=== BLOB RECOVERY (world-locked occluder, local-mean-matched so only texture differs) ===")
print("  %-8s %7s %7s | %-28s | %-28s"%("blob","cover","nobs","median plate err vs truth","LTS+huber plate err vs truth"))
for name,fx,cov in BLOBS:
    m=blob_mask(name)&(nobs>0)
    e1=np.abs(plate_dirty_med[m]-plate_clean[m]); e2=np.abs(plate_dirty_lts[m]-plate_clean[m])
    print("  %-8s %6.2f %7.1f | p50 %6.2f p90 %6.2f >3sig %4.1f%% | p50 %6.2f p90 %6.2f >3sig %4.1f%%"%(
        name,cov,np.median(nobs[m]),
        np.median(e1),np.percentile(e1,90),100*(e1>3*SIG).mean(),
        np.median(e2),np.percentile(e2,90),100*(e2>3*SIG).mean()))

print()
print("=== DOES THE PIPELINE FLAG THE BAKED-IN REGION? (outlier-vs-plate mask, all 4 designs use this) ===")
tau=max(4*SIG,3.0)
for name,fx,cov in BLOBS:
    m=blob_mask(name)
    r=np.abs(stack_dirty[:,m]-plate_dirty_med[m][None,:])
    flag=(r>tau)
    valid=~np.isnan(r)
    print("  %-8s outlier-flagged share of its own samples: %.3f  (elsewhere in mosaic: baseline below)"%(name,np.nansum(flag)/max(valid.sum(),1)))
bg=(nobs>=20)&~blob_mask("always")&~blob_mask("occ60")&~blob_mask("occ45")
sub=np.where(bg)
sel=(sub[0][::7],sub[1][::7])
r=np.abs(stack_dirty[:,sel[0],sel[1]]-plate_dirty_med[sel][None,:])
print("  baseline outlier share on unmodified mosaic: %.3f"%(np.nansum(r>tau)/max((~np.isnan(r)).sum(),1)))
np.save('/home/banou/dev/cadence/scratch/lens-truepixels/tmp_off.npy',off)
print("total %.1fs"%(time.time()-t0))
