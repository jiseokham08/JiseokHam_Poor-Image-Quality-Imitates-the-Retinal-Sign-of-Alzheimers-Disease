import cv2, numpy as np, glob, json
fs = sorted(glob.glob('Visoscope/*'))
res = []
prof_all = []
for f in fs:
    im = cv2.imread(f); h, w = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    m = (cv2.GaussianBlur(gray,(0,0),3) > 15).astype(np.uint8)
    cnts,_ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    (cx,cy),r = cv2.minEnclosingCircle(c)
    area_r = np.sqrt(cv2.contourArea(c)/np.pi)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    V = hsv[...,2].astype(float); S = hsv[...,1].astype(float)
    yy,xx = np.mgrid[0:h,0:w]; rr = np.sqrt((xx-cx)**2+(yy-cy)**2)/area_r
    bins = np.linspace(0,1,21); prof=[]
    for a,b in zip(bins[:-1],bins[1:]):
        sel=(rr>=a)&(rr<b); prof.append(np.median(V[sel]))
    prof=np.array(prof); prof_all.append(prof/np.max(prof[:8]))
    refl = ((V>240)&(S<60)&(rr<0.4)).astype(np.uint8)
    n,lab,st,cen = cv2.connectedComponentsWithStats(refl)
    blobs=[(st[i,4], cen[i]) for i in range(1,n) if 5<=st[i,4]<=2000]
    B,G,R = [im[...,k].astype(float) for k in range(3)]
    ring=(rr>0.8)&(rr<=1.0)
    flare = ring & (V>200) & ((G > 0.75*R) | (S<80))
    flare_frac = flare.sum()/ring.sum()
    top = (rr<0.95)&((cy-yy)/area_r>0.6); bot=(rr<0.95)&((yy-cy)/area_r>0.6)
    tb = np.median(V[top])/max(np.median(V[bot]),1)
    ins = rr<0.9
    res.append(dict(f=f.split('/')[-1], w=w,h=h, cx=round(cx), cy=round(cy), r_area=round(area_r), fill=round(2*area_r/min(h,w),3),
        n_reflex=len(blobs), reflex_px=[int(b[0]) for b in blobs][:4],
        reflex_sep=(round(float(np.linalg.norm(blobs[0][1]-blobs[1][1])),1) if len(blobs)>=2 else None),
        flare_frac=round(float(flare_frac),4), top_bot=round(float(tb),3),
        rgb=[round(float(R[ins].mean())),round(float(G[ins].mean())),round(float(B[ins].mean()))],
        green_contrast=round(float(G[ins].std()),1)))
P=np.array(prof_all)
print(json.dumps(res[:5],indent=0))
import statistics as st
def s(k): v=[r[k] for r in res if r[k] is not None]; return (round(np.median(v),3), round(min(v),3), round(max(v),3))
for k in ['r_area','fill','n_reflex','reflex_sep','flare_frac','top_bot','green_contrast']: print(k, s(k))
print('reflex count dist', np.bincount([r['n_reflex'] for r in res]))
print('rgb median', np.median([r['rgb'] for r in res],axis=0))
print('radial profile (median, normalized) r=0..1 step .05:', np.round(np.median(P,axis=0),2))
json.dump(res, open('viso_measure.json','w'))
