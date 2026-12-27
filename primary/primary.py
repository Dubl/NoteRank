"""One frozen scoring path for private NoteRank research. Pass ordered grayscale regions."""
from pathlib import Path
import sys, json, hashlib
BASE=Path(__file__).resolve().parent
ENGINE=BASE/'engine'
sys.path.insert(0,str(ENGINE))
import numpy as np
from compare import extract_inputs, vector, images
VERSION='noterank-primary-two_view_50-v1'
def verify():
    for line in (ENGINE/'primary.sha256').read_text().splitlines():
        expected,name=line.split('  ')
        if hashlib.sha256((ENGINE/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('Unexpected frozen file '+name)
verify()
with np.load(BASE/'reference.npz',allow_pickle=False) as f:
    NOTE=f['note']
    IAM=f['iam']
if NOTE.shape!=(7168,) or IAM.shape!=(657,) or not np.isfinite(IAM).all() or not np.isfinite(NOTE).all():
    raise RuntimeError('Invalid study references')
def embed(regions):
    if not len(regions) or any(a is None or a.ndim!=2 or a.dtype!=np.uint8 or min(a.shape)<12 or np.ptp(a)==0 for a in regions):
        raise ValueError('Expected nonempty 8-bit grayscale handwriting crops')
    try:
        features=extract_inputs(regions)
        z=vector(features,augmented=False)[0]
    except (ValueError,AssertionError) as error:
        raise ValueError('Insufficient usable handwriting features') from error
    if z.shape!=NOTE.shape or not np.isfinite(z).all() or abs(np.linalg.norm(z)-1)>1e-5:
        raise ValueError('Invalid embedding')
    return z
def score(regions):
    s=float(embedded_similarity(embed(regions)))
    return dict(method=VERSION,similarity=s,rank=1+int((IAM>s).sum()),out_of=658)
def embedded_similarity(z):
    return z@NOTE
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('python primary.py PATH_TO_CROP_DIRECTORY')
    print(json.dumps(score(images(sys.argv[1])),allow_nan=False))
