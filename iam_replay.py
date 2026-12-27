"""Recompute IAM searches in a clean workspace with authorized local inputs."""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRIMARY = ROOT / 'primary'
ENGINE = PRIMARY / 'engine'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('--refit', action='store_true',help='Learn new weights in a separate folder')
    args = p.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    dest = ROOT/'work'/('refit' if args.refit else 'iam')
    if dest.exists():
        raise SystemExit(f'Use a fresh workspace. Move {dest} aside first.')
    inputs = []
    for line in (ENGINE/'hashes.txt').read_text().splitlines():
        expected, name = line.split()
        path = (args.inputs/name).resolve()
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
                raise SystemExit('Unexpected SHA-256 for '+name)
        inputs.append(path)
    dest.mkdir(parents=True)
    for path in inputs:
        (dest/path.name).symlink_to(path)
    for src in ENGINE.glob('*.py'):
        shutil.copyfile(src,dest/src.name)
    if not args.refit:
        for name in ['metric.npz','vocab.npz','choice.json']:
            shutil.copyfile(ENGINE/name,dest/name)
    steps=['patches','contours']
    if args.refit:
        steps.append('local')
    steps.append('vectors')
    if args.refit:
        steps.append('choose')
    for step in steps+['test']:
        subprocess.run([sys.executable,step+'.py'],cwd=dest,check=True)
    if args.refit:
        print('Candidate model and evaluation in',dest)
        return
    subprocess.run([sys.executable,PRIMARY/'verify_iam.py',dest],check=True,cwd=dest)
    os.chdir(dest)
    sys.path.insert(0,str(dest))
    import numpy as np
    from patches import details
    from choose import data, sims
    ref, q, ix, split, _ = details()
    with np.load('metric.npz',allow_pickle=False) as model:
        scores=sims(data(ref),data([q[i] for i in split[150:]]),model)['two_view_50']
    np.savez('scores.npz',scores=scores,truth=ix[split[150:]])
    subprocess.run([sys.executable,ROOT/'margins.py','--matrix','scores.npz'],check=True)


if __name__=='__main__':
    main()
