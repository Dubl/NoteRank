"""Compare two folders of ordered grayscale regions locally."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent/'primary'))
import primary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('first')
    p.add_argument('second')
    args=p.parse_args()
    a,b=(primary.embed(primary.images(path)) for path in [args.first,args.second])
    print('Contour cosine:',float(2*(a[:1024]@b[:1024])))
    print('Local cosine:',float(2*(a[1024:]@b[1024:])))
    print('Combined similarity:',float(a@b))


if __name__=='__main__':
    main()
