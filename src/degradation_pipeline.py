import cv2
import numpy as np


def apply_motion_blur(image, kernel_size=9, angle=0):
    kernel = np.zeros((kernel_size, kernel_size))
    kernel[kernel_size // 2, :] = np.ones(kernel_size)
    center = (kernel_size // 2, kernel_size // 2)
    rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot_matrix, (kernel_size, kernel_size))
    kernel = kernel / np.sum(kernel) if np.sum(kernel) != 0 else kernel
    return cv2.filter2D(image, -1, kernel)


def apply_defocus_blur(image, sigma=2.0):
    ksize = int(sigma * 6) | 1
    return cv2.GaussianBlur(image, (ksize, ksize), sigma)


def apply_noise(image, sigma=10):
    noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def apply_vignetting(image, strength=0.5):
    rows, cols = image.shape[:2]
    yy, xx = np.mgrid[0:rows, 0:cols]
    center_y, center_x = rows / 2, cols / 2
    max_dist = np.sqrt(center_x**2 + center_y**2)
    dist = np.sqrt((xx - center_x) ** 2 + (yy - center_y) ** 2)
    mask = 1 - strength * (dist / max_dist)
    mask = np.clip(mask, 0, 1)
    mask = np.stack([mask] * 3, axis=-1) if image.ndim == 3 else mask
    return np.clip(image.astype(np.float32) * mask, 0, 255).astype(np.uint8)


def apply_uneven_illumination(image, strength=0.4, direction="horizontal"):
    rows, cols = image.shape[:2]
    if direction == "horizontal":
        gradient = np.linspace(1 - strength, 1 + strength, cols)
        gradient = np.tile(gradient, (rows, 1))
    else:
        gradient = np.linspace(1 - strength, 1 + strength, rows)
        gradient = np.tile(gradient.reshape(-1, 1), (1, cols))
    gradient = np.stack([gradient] * 3, axis=-1) if image.ndim == 3 else gradient
    return np.clip(image.astype(np.float32) * gradient, 0, 255).astype(np.uint8)


SEVERITY_PRESETS = {
    0: dict(motion_k=1,  defocus_sigma=0.0, noise_sigma=0,  vignette=0.0, illum=0.0),
    1: dict(motion_k=5,  defocus_sigma=1.0, noise_sigma=5,  vignette=0.15, illum=0.10),
    2: dict(motion_k=9,  defocus_sigma=2.5, noise_sigma=12, vignette=0.30, illum=0.20),
    3: dict(motion_k=15, defocus_sigma=4.5, noise_sigma=22, vignette=0.45, illum=0.30),
    4: dict(motion_k=21, defocus_sigma=7.0, noise_sigma=35, vignette=0.60, illum=0.40),
}


def degrade_image(image, severity_level, seed=None):
    if seed is not None:
        np.random.seed(seed)

    if severity_level not in SEVERITY_PRESETS:
        raise ValueError(f"severity_level must be 0-4, got {severity_level}")

    p = SEVERITY_PRESETS[severity_level]
    result = image.copy()

    if p["motion_k"] > 1:
        angle = np.random.uniform(0, 180)
        result = apply_motion_blur(result, kernel_size=p["motion_k"], angle=angle)
    if p["defocus_sigma"] > 0:
        result = apply_defocus_blur(result, sigma=p["defocus_sigma"])
    if p["vignette"] > 0:
        result = apply_vignetting(result, strength=p["vignette"])
    if p["illum"] > 0:
        direction = np.random.choice(["horizontal", "vertical"])
        result = apply_uneven_illumination(result, strength=p["illum"], direction=direction)
    if p["noise_sigma"] > 0:
        result = apply_noise(result, sigma=p["noise_sigma"])

    return result


def blur_score(image, denoise_first=True, median_kernel=9):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    if denoise_first:
        gray = cv2.medianBlur(gray, median_kernel)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def illumination_uniformity(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    quadrants = [
        gray[0:h // 2, 0:w // 2],
        gray[0:h // 2, w // 2:w],
        gray[h // 2:h, 0:w // 2],
        gray[h // 2:h, w // 2:w],
    ]
    medians = [np.median(q) for q in quadrants]
    return float(np.std(medians))


def contrast_score(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    return float(gray.std())


RETFOUND_INPUT_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def resize_and_pad(image, target_size=RETFOUND_INPUT_SIZE):
    h, w = image.shape[:2]
    size = max(h, w)
    padded = np.zeros((size, size, 3), dtype=image.dtype) if image.ndim == 3 else np.zeros((size, size), dtype=image.dtype)
    y_off = (size - h) // 2
    x_off = (size - w) // 2
    padded[y_off:y_off + h, x_off:x_off + w] = image
    resized = cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_AREA)
    return resized


def normalize_for_model(image):
    img_float = image.astype(np.float32) / 255.0
    normalized = (img_float - IMAGENET_MEAN) / IMAGENET_STD
    return normalized


def preprocess_image(image, target_size=RETFOUND_INPUT_SIZE, normalize=True):
    resized = resize_and_pad(image, target_size)
    if normalize:
        return normalize_for_model(resized)
    return resized


def quality_report(image):
    return {
        "blur_score": round(blur_score(image), 2),
        "illumination_uniformity": round(illumination_uniformity(image), 2),
        "contrast": round(contrast_score(image), 2),
    }