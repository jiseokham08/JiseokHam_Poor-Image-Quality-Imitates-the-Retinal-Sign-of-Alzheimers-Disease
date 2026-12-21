import cv2
import numpy as np

import degradation_pipeline as dp


def fundus_mask(image, threshold=15):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    m = (cv2.GaussianBlur(gray, (0, 0), 3) > threshold).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h, w = gray.shape
    if not cnts:
        cx, cy, r = w / 2, h / 2, min(h, w) / 2
    else:
        c = max(cnts, key=cv2.contourArea)
        (cx, cy), _ = cv2.minEnclosingCircle(c)
        r = np.sqrt(cv2.contourArea(c) / np.pi)
    yy, xx = np.mgrid[0:h, 0:w]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    return mask, float(cx), float(cy), float(r)


def _radius_map(shape, cx, cy, r):
    h, w = shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    return np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r, xx, yy


def _blend(image, color, alpha):
    a = np.clip(alpha, 0, 1)[..., None]
    out = image.astype(np.float32) * (1 - a) + np.asarray(color, np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_corneal_reflex(image, dot_radius=0.004, separation=0.054,
                         halo=0.0, jitter=0.02, rng=None):
    rng = rng or np.random.default_rng()
    mask, cx, cy, r = fundus_mask(image)
    d = 2 * r
    ox, oy = rng.normal(0, jitter * d, 2)
    h, w = image.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    alpha = np.zeros((h, w), np.float32)
    for sx in (-0.5, 0.5):
        px, py = cx + ox + sx * separation * d, cy + oy
        dist = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        core = (dist <= dot_radius * d).astype(np.float32)
        glow = np.exp(-0.5 * (dist / (halo * d)) ** 2) * 0.6 if halo > 0 else 0
        alpha = np.maximum(alpha, np.maximum(core, glow))
    alpha *= mask
    return _blend(image, (255, 255, 255), alpha)


def apply_rim_falloff(image, knee=0.75, edge=0.63):
    mask, cx, cy, r = fundus_mask(image)
    rho, _, _ = _radius_map(image.shape, cx, cy, r)
    t = np.clip((rho - knee) / max(1 - knee, 1e-6), 0, 1)
    gain = 1 - (1 - edge) * (1 - np.cos(np.pi * t)) / 2
    gain = np.where(mask, gain, 1.0).astype(np.float32)
    out = image.astype(np.float32) * gain[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


_FLARE_COLORS = np.array([[255, 255, 230],
                          [200, 255, 120],
                          [80, 200, 255]],
                         np.float32)


def apply_edge_flare(image, strength=0.55, arc_deg=60, width=0.18,
                     angle_deg=None, rng=None):
    rng = rng or np.random.default_rng()
    mask, cx, cy, r = fundus_mask(image)
    rho, xx, yy = _radius_map(image.shape, cx, cy, r)
    ang = np.degrees(np.arctan2(yy - cy, xx - cx))
    a0 = rng.uniform(-180, 180) if angle_deg is None else angle_deg
    dang = (ang - a0 + 180) % 360 - 180
    ang_w = np.exp(-0.5 * (dang / (arc_deg / 2.355)) ** 2)
    t = np.clip((rho - (1 - width)) / width, 0, 1)
    rad_w = np.sin(np.pi * np.clip(t * 0.8 + 0.1, 0, 1)) ** 0.3 * (t > 0) * (rho <= 1)
    tt = t[..., None]
    col = np.where(tt < 0.5,
                   _FLARE_COLORS[0] + (_FLARE_COLORS[1] - _FLARE_COLORS[0]) * (tt / 0.5),
                   _FLARE_COLORS[1] + (_FLARE_COLORS[2] - _FLARE_COLORS[1]) * ((tt - 0.5) / 0.5))
    alpha = (strength * ang_w * rad_w * mask)[..., None]
    out = image.astype(np.float32) * (1 - alpha) + col * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_lid_shadow(image, extent=0.35, darkness=0.7, softness=0.08):
    mask, cx, cy, r = fundus_mask(image)
    h, w = image.shape[:2]
    yy = np.mgrid[0:h, 0:w][0].astype(np.float32)
    top = cy - r
    edge_y = top + extent * 2 * r
    s = 1 / (1 + np.exp((yy - edge_y) / (softness * 2 * r / 4)))
    gain = 1 - (1 - darkness) * s
    gain = np.where(mask, gain, 1.0).astype(np.float32)
    out = image.astype(np.float32) * gain[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_fov_crop(image, keep=0.8):
    mask, cx, cy, r = fundus_mask(image)
    rho, _, _ = _radius_map(image.shape, cx, cy, r)
    out = image.copy()
    out[rho > keep] = 0
    return out


VISOSCOPE_GR = 0.53
VISOSCOPE_BR = 0.29


def apply_color_cast(image, amount=0.5, target_gr=VISOSCOPE_GR,
                     target_br=VISOSCOPE_BR):
    mask, *_ = fundus_mask(image)
    img = image.astype(np.float32)
    R, G, B = (img[..., k][mask].mean() + 1e-6 for k in range(3))
    g_gain = (1 - amount) + amount * (target_gr / (G / R))
    b_gain = (1 - amount) + amount * (target_br / (B / R))
    img[..., 1] *= g_gain
    img[..., 2] *= b_gain
    return np.clip(img, 0, 255).astype(np.uint8)


def apply_jpeg(image, quality=50):
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


_P = dp.SEVERITY_PRESETS

SINGLE_PRESETS = {
    "motion_blur":   {L: dict(kernel_size=_P[L]["motion_k"]) for L in range(1, 5)},
    "defocus":       {L: dict(sigma=_P[L]["defocus_sigma"]) for L in range(1, 5)},
    "noise":         {L: dict(sigma=_P[L]["noise_sigma"]) for L in range(1, 5)},
    "vignetting":    {L: dict(strength=_P[L]["vignette"]) for L in range(1, 5)},
    "uneven_illum":  {L: dict(strength=_P[L]["illum"]) for L in range(1, 5)},
    "reflex": {
        1: dict(dot_radius=0.003, halo=0.0),
        2: dict(dot_radius=0.004, halo=0.0),
        3: dict(dot_radius=0.009, halo=0.02),
        4: dict(dot_radius=0.015, halo=0.05),
    },
    "rim_falloff": {
        1: dict(knee=0.85, edge=0.85),
        2: dict(knee=0.75, edge=0.63),
        3: dict(knee=0.65, edge=0.45),
        4: dict(knee=0.55, edge=0.25),
    },
    "edge_flare": {
        1: dict(strength=0.35, arc_deg=40),
        2: dict(strength=0.55, arc_deg=60),
        3: dict(strength=0.75, arc_deg=90),
        4: dict(strength=0.95, arc_deg=120),
    },
    "lid_shadow": {
        1: dict(extent=0.20, darkness=0.85),
        2: dict(extent=0.30, darkness=0.70),
        3: dict(extent=0.40, darkness=0.57),
        4: dict(extent=0.55, darkness=0.40),
    },
    "fov_crop": {
        1: dict(keep=0.90),
        2: dict(keep=0.80),
        3: dict(keep=0.70),
        4: dict(keep=0.60),
    },
    "color_cast": {
        1: dict(amount=0.25),
        2: dict(amount=0.50),
        3: dict(amount=0.75),
        4: dict(amount=1.00),
    },
    "jpeg": {
        1: dict(quality=70),
        2: dict(quality=50),
        3: dict(quality=30),
        4: dict(quality=15),
    },
}

DEGRADATION_TYPES = list(SINGLE_PRESETS)


def degrade_single(image, dtype, level, seed=None):
    if dtype not in SINGLE_PRESETS:
        raise ValueError(f"unknown dtype {dtype!r}; choose from {DEGRADATION_TYPES}")
    if level == 0:
        return image.copy()
    if level not in (1, 2, 3, 4):
        raise ValueError(f"level must be 0-4, got {level}")
    rng = np.random.default_rng(seed)
    p = SINGLE_PRESETS[dtype][level]

    if dtype == "motion_blur":
        return dp.apply_motion_blur(image, angle=rng.uniform(0, 180), **p)
    if dtype == "defocus":
        return dp.apply_defocus_blur(image, **p)
    if dtype == "noise":
        np.random.seed(None if seed is None else seed)
        return dp.apply_noise(image, **p)
    if dtype == "vignetting":
        return dp.apply_vignetting(image, **p)
    if dtype == "uneven_illum":
        return dp.apply_uneven_illumination(
            image, direction=rng.choice(["horizontal", "vertical"]), **p)
    if dtype == "reflex":
        return apply_corneal_reflex(image, rng=rng, **p)
    if dtype == "rim_falloff":
        return apply_rim_falloff(image, **p)
    if dtype == "edge_flare":
        return apply_edge_flare(image, rng=rng, **p)
    if dtype == "lid_shadow":
        return apply_lid_shadow(image, **p)
    if dtype == "fov_crop":
        return apply_fov_crop(image, **p)
    if dtype == "color_cast":
        return apply_color_cast(image, **p)
    if dtype == "jpeg":
        return apply_jpeg(image, **p)


P_FLARE = 18 / 61
P_LID_SHADOW = 8 / 61


def degrade_device(image, level, seed=None):
    if level == 0:
        return image.copy()
    rng = np.random.default_rng(seed)
    S = SINGLE_PRESETS
    out = apply_color_cast(image, **S["color_cast"][level])
    out = apply_rim_falloff(out, **S["rim_falloff"][level])
    if rng.random() < P_LID_SHADOW:
        out = apply_lid_shadow(out, **S["lid_shadow"][level])
    if rng.random() < P_FLARE:
        out = apply_edge_flare(out, rng=rng, **S["edge_flare"][level])
    out = dp.apply_defocus_blur(out, **SINGLE_PRESETS["defocus"][level])
    out = apply_corneal_reflex(out, rng=rng, **S["reflex"][level])
    np.random.seed(None if seed is None else seed)
    out = dp.apply_noise(out, **SINGLE_PRESETS["noise"][level])
    out = apply_jpeg(out, **S["jpeg"][level])
    return out
