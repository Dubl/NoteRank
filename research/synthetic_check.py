"""Exercise both branches with artificial strokes and newly fitted toy weights."""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
sys.path.insert(0, str(Path(__file__).resolve().parent / "primary/engine"))

import cv2 as cv
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import noterank
import choose
import compare
import local
from patches import extract


def strokes(style, variant):
    rng = np.random.default_rng(100 * style + variant)
    page = np.full((200, 560), 255, np.uint8)
    for y in (40, 100, 160):
        for x in range(26, 535, 38):
            dx, dy = rng.integers(-3, 4, 2)
            center = (int(x + dx), int(y + dy))
            cv.ellipse(page, center, (8 + style, 16), style * 18, 0, 300,
                       25, 3 + style % 3, cv.LINE_AA)
            cv.line(page, center, (x + 15, y + 14 - style * 5), 30, 3, cv.LINE_AA)
    return [page]


def main():
    with TemporaryDirectory() as tmp:
        compare.ROOT = Path(tmp)
        gallery = [strokes(k, 0) for k in range(6)]
        patches = [np.vstack(extract(lines)) for lines in gallery]
        local.read = patches.__getitem__
        np.savez(compare.ROOT / "vocab.npz", **local.learn(range(len(gallery))))

        def features(images):
            return [np.vstack(blocks) for blocks in zip(*map(compare.extract_inputs, images))]

        refs = features(gallery)
        probes = features([strokes(k, 1) for k in range(6)])
        ruled = features([strokes(k, 2) for k in range(6)])
        model = choose.fit(refs, probes, ruled, np.arange(6))
        np.savez(compare.ROOT / "metric.npz", **model)
        a, b = compare.vector(refs), compare.vector(probes)
        assert a.shape == b.shape == (6, 7168)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        for branch in [a[:, :1024], a[:, 1024:]]:
            np.testing.assert_allclose(np.sum(branch**2, axis=1), .5, atol=1e-6)
        np.testing.assert_allclose(b @ a.T, choose.sims(refs, probes, model)["two_view_50"], atol=1e-6)
        # Compare the public API with the historical engine on the same pixels.
        files = [compare.ROOT / name for name in ("a.png", "b.png")]
        for path, page in zip(files, (gallery[0], strokes(1, 1))):
            if not cv.imwrite(str(path), page[0]):
                raise RuntimeError("Failed to write temporary fixture")
        pair = noterank.compare(*files, model=compare.ROOT)
        np.testing.assert_allclose(pair.similarity, a[0] @ b[1], atol=1e-6)
        print("PASS public pair scorer and archived engine agree")
        print("PASS synthetic extraction, vocabulary, metric fit, branch weights and similarity")


if __name__ == "__main__":
    main()
