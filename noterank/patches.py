"""Describe small stroke neighborhoods with upright RootSIFT and VLAD pooling."""
import cv2 as cv
import numpy as np


def patch_vector(images, height, vocab):
    from scipy.sparse import csr_matrix

    scale = float(np.clip(32 / height, 0.15, 4.5))
    descriptors = np.vstack([_upright_sift(image, scale) for image in images])
    if not len(descriptors):
        raise ValueError("No usable stroke details. Try a sharper sample with more writing.")

    # RootSIFT, then a learned 128-to-64 dimensional projection.
    data = descriptors.astype(np.float32)
    roots = np.sqrt(data / np.maximum(1, data.sum(axis=1, keepdims=True)))
    projected = (roots - vocab["mu"]) @ vocab["P"]

    # Sum offsets from each patch's nearest center in the 96-center vocabulary.
    centers = vocab["C"]
    affinity = 2 * (projected @ centers.T) - (centers * centers).sum(axis=1)
    labels = affinity.argmax(axis=1)
    membership = csr_matrix(
        (np.ones(len(labels), np.float32), (labels, np.arange(len(labels)))),
        shape=(len(centers), len(labels)),
    )
    offsets = (membership @ (projected - centers[labels])).ravel()
    pooled = np.sign(offsets) * np.sqrt(abs(offsets))
    return pooled / max(np.linalg.norm(pooled), 1e-12)


def _upright_sift(image, scale):
    method = cv.INTER_AREA if scale < 1 else cv.INTER_CUBIC
    resized = cv.resize(image, None, fx=scale, fy=scale, interpolation=method)
    sift = cv.SIFT_create(nOctaveLayers=3, contrastThreshold=0.05, edgeThreshold=12)
    seen, points = set(), []
    for point in sift.detect(resized, None):
        key = (point.pt, point.size)
        if not 2.5 <= point.size <= 25 or key in seen:
            continue
        seen.add(key)
        point.angle = 0  # Preserve the slant of the writing.
        points.append(point)
    if not points:
        return np.empty((0, 128), np.uint8)
    return np.clip(sift.compute(resized, points)[1], 0, 255).astype(np.uint8)
