"""Print intermediate checksums for comparison with the original research machine."""
import hashlib
import os
import platform
import sys

from primary_audit import BASE, REPLAY, verify


def trace():
    verify()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    sys.path.insert(0,str(BASE))
    import rebuild
    import primary
    import patches
    import local
    import numpy as np
    import cv2
    from threadpoolctl import threadpool_info
    print(platform.python_version(), np.__version__, cv2.__version__, cv2.getCPUFeaturesLine())
    print([(t["version"],t.get("architecture")) for t in threadpool_info()])
    def record(label, a):
        print(label,a.shape,a.dtype,hashlib.sha256(a.tobytes()).hexdigest())
    pages = rebuild.load(REPLAY)["note"]
    blocks = patches.extract(pages)
    for i,block in enumerate(blocks,1):
        record(f"page-{i}-upright-sift",block)
    features = np.vstack(blocks)
    record("root",local.root(features))
    with np.load(BASE/"engine/vocab.npz") as vocab:
        record("pool",local.pool(features,dict(vocab)))
    vector = primary.embed(pages)
    record("query",vector)
    diff = abs(vector-primary.NOTE)
    print("coordinates above tolerance",int((diff>1e-6).sum()),"largest error",diff.max(),"at",diff.argmax())


if __name__=="__main__":
    trace()
