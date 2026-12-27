"""Count pairs of edge directions at two distances along an ink outline."""
import cv2 as cv
import numpy as np

CROSS = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))


def original_counts(images):
    return _histogram(_original_mask(image) for image in images)


def cleaned_counts(images, height):
    scale = float(np.clip(22 / height, 0.1, 5))
    return _histogram(_clean_mask(image, scale) for image in images)


def _binary(image):
    return cv.threshold(image, 0, 1, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1]


def _original_mask(image):
    # The archived model uses a one-third-size copy for this view.
    small = cv.resize(image, None, fx=1/3, fy=1/3, interpolation=cv.INTER_AREA)
    ink = cv.medianBlur(_binary(small), 3)
    changes = np.count_nonzero(ink[:, 1:] != ink[:, :-1])
    changes += np.count_nonzero(ink[1:] != ink[:-1])
    if ink.any() and ink.sum() / max(1, changes) < 1.15:
        ink = cv.dilate(ink, CROSS)
    return cv.morphologyEx(ink, cv.MORPH_OPEN, CROSS)


def _clean_mask(image, scale):
    # Threshold at twice the target resolution, then average down.
    method = cv.INTER_AREA if scale * 2 < 1 else cv.INTER_CUBIC
    resized = cv.resize(image, None, fx=scale * 2, fy=scale * 2, interpolation=method)
    high = cv.medianBlur(_binary(resized), 3)
    h, w = high.shape
    small = cv.resize(high * 255, ((w + 1)//2, (h + 1)//2), interpolation=cv.INTER_AREA)
    return (small >= 128).astype(np.uint8)


def _direction(delta):
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    return np.floor(angles * 8 / np.pi + 0.5).astype(int) % 16


def _histogram(masks):
    counts = np.zeros((2, 256))
    for mask in masks:
        paths, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)
        for path in paths:
            if len(path) < 24:
                continue
            points = path[:, 0, :]
            for row, step in zip(counts, (4, 9)):
                # Match the study by skipping each contour's first and last
                # step points. No pair crosses a contour boundary.
                middle = points[step:-step]
                incoming = _direction(middle - points[:-2*step])
                outgoing = _direction(points[2*step:] - middle)
                row += np.bincount(16 * incoming + outgoing, minlength=256)
    totals = counts.sum(axis=1, keepdims=True)
    if not totals.all():
        raise ValueError("Too few ink contours. Try a larger, sharper crop with more writing.")
    return np.sqrt(counts / totals).ravel() / 2
