"""Read handwriting samples, estimate paper brightness and suppress ruled lines."""
from pathlib import Path

import cv2 as cv
import numpy as np

FORMATS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def read_sample(path):
    """A file is one page. A folder groups line crops into one sample."""
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in FORMATS)
    else:
        files = [path]
    if not files:
        raise ValueError(f"No handwriting images in {path}")
    images = []
    for file in files:
        if not file.is_file() or file.suffix.lower() not in FORMATS:
            raise ValueError(f"Expected a local image or folder of images: {file}")
        image = cv.imread(str(file), cv.IMREAD_GRAYSCALE)
        if image is None or min(image.shape) < 12 or not np.ptp(image):
            raise ValueError(f"Unreadable, tiny or blank image: {file}")
        images.append(image)
    return images


def prepare(images):
    clean = [_remove_rules(_flatten_paper(image)) for image in images]
    height = _typical_height(clean)
    return clean, height


def _typical_height(images):
    # Median connected-component height weighted by square root of ink area.
    components = []
    for image in images:
        mask = cv.threshold(image, 0, 1, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1]
        stats = cv.connectedComponentsWithStats(mask, 8)[2]
        components.append(stats[1:, 2:])
    width, height, area = np.concatenate(components).T
    keep = (height >= 4) & (area >= 8) & (width <= 5 * height) & (width * 15 >= height)
    if not keep.any():
        raise ValueError("No usable ink found. Crop around dark handwriting on light paper.")
    order = np.argsort(height[keep])
    weights = area[keep][order].astype(float) ** 0.5
    middle = np.searchsorted(weights.cumsum(), weights.sum() / 2)
    return int(height[keep][order][middle])


def _flatten_paper(image):
    size = max(15, min(101, round(image.shape[1] * 0.065) | 1))
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (size, size))
    paper = cv.morphologyEx(image, cv.MORPH_CLOSE, kernel)
    paper = cv.blur(paper, (size, size))
    flat = cv.divide(image, np.maximum(paper, 64), scale=255)
    flat[flat >= 242] = 255
    return flat


def _remove_rules(image):
    """Replace long, nearly horizontal ridges while retaining darker ink."""
    h, w = image.shape
    if w < 160 or h < 30:
        return image
    radius = max(2, round(w * 0.0025))
    white = cv.morphologyEx(image, cv.MORPH_CLOSE, np.ones((2*radius + 1, 1), np.uint8))
    ridge = cv.subtract(white, image)
    candidates = (ridge >= 30).astype(np.uint8)
    if candidates.sum() < w * 0.50:
        return image
    tol = max(1, round(w * 0.0015))
    near = cv.dilate(candidates, np.ones((2*tol + 1, 1), np.uint8))
    lines = cv.HoughLines(near, 1, np.pi / 1440, int(0.57 * w),
                          min_theta=np.pi/2 - 0.0349, max_theta=np.pi/2 + 0.0349)
    if lines is None:
        return image
    x = np.arange(w)
    taken = []
    mask = np.zeros_like(image)
    for rho, theta in lines.reshape(-1, 2):
        y = np.rint((rho - x * np.cos(theta)) / np.sin(theta)).astype(int)
        if any(abs(y[w//2] - b) < 4 * radius for b in taken):
            continue
        valid = (y >= 0) & (y < h)
        if near[y[valid], x[valid]].sum() < 0.66 * w:
            continue
        strip = np.clip(y[None, :] + np.arange(-tol-1, tol+2)[:, None], 0, h-1)
        good = (ridge[strip, x].max(axis=0) >= 30) & valid
        if good.sum() < 0.66 * w:
            continue
        level = np.percentile(image[strip, x].min(axis=0)[good], 62)
        taken.append(y[w//2])
        band = np.clip(y[None, :] + np.arange(-radius-1, radius+2)[:, None], 0, h-1)
        remove = (ridge[band, x] >= 15) & (image[band, x].astype(float) >= level - 24)
        mask[band, x] |= remove.astype(np.uint8)
    out = image.copy()
    out[mask > 0] = white[mask > 0]
    return out
