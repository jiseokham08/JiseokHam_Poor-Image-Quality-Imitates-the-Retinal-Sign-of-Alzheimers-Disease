import cv2
import numpy as np

D0 = 540.0


def _fundus_mask(img, thr=15):
    g = img.max(axis=2)
    m = (g > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    m = (lab == k).astype(np.uint8)
    ys, xs = np.where(m > 0)
    d = max(xs.max() - xs.min(), ys.max() - ys.min()) + 1
    return m, d


def standardise(img):
    fm = _fundus_mask(img)
    if fm is None:
        return None
    m, d = fm
    s = D0 / d
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return (cv2.resize(img, None, fx=s, fy=s, interpolation=interp),
            cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST), d)


def edge_width(img, mask, n_edges=3000, half=14, seed=7):
    rng = np.random.default_rng(seed)
    g = img[:, :, 1].astype(np.float32)
    sat = (img.max(axis=2) > 235).astype(np.uint8)
    sat = cv2.dilate(sat, np.ones((15, 15), np.uint8))
    inner = cv2.erode(mask, np.ones((31, 31), np.uint8))
    ok = (inner > 0) & (sat == 0)
    gs = cv2.GaussianBlur(g, (0, 0), 1.0)
    gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    v = mag[ok]
    if v.size < 1000:
        return (np.nan, np.nan), 0
    hi = np.percentile(v, 97)
    can = cv2.Canny(cv2.convertScaleAbs(gs), float(0.5 * hi) * 4, float(hi) * 4, L2gradient=True)
    ys, xs = np.where((can > 0) & ok)
    if len(ys) < 50:
        ys, xs = np.where((mag >= np.percentile(v, 98)) & ok)
    if len(ys) == 0:
        return (np.nan, np.nan), 0
    idx = rng.choice(len(ys), size=min(n_edges, len(ys)), replace=False)
    ys, xs = ys[idx], xs[idx]
    ux = gx[ys, xs] / (mag[ys, xs] + 1e-6)
    uy = gy[ys, xs] / (mag[ys, xs] + 1e-6)
    t = np.arange(-half, half + 0.01, 0.5, dtype=np.float32)
    mapx = (xs[:, None] + ux[:, None] * t[None, :]).astype(np.float32)
    mapy = (ys[:, None] + uy[:, None] * t[None, :]).astype(np.float32)
    prof = cv2.remap(g, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    widths, c = [], len(t) // 2
    for p in prof:
        i = c
        while i > 0 and p[i - 1] <= p[i]:
            i -= 1
        j = c
        while j < len(p) - 1 and p[j + 1] >= p[j]:
            j += 1
        lo, hi_v = p[i], p[j]
        if hi_v - lo < 3:
            continue
        seg, tt = p[i:j + 1], t[i:j + 1]
        widths.append(np.interp(lo + 0.9 * (hi_v - lo), seg, tt) - np.interp(lo + 0.1 * (hi_v - lo), seg, tt))
    if len(widths) < 30:
        return (np.nan, np.nan), len(widths)
    return (float(np.median(widths)), float(np.percentile(widths, 25))), len(widths)


def blur_score(img):
    st = standardise(img)
    if st is None:
        return np.nan, np.nan, 0
    im, m, d = st
    (_, w25), n = edge_width(im, m)
    return w25, float(d), n
