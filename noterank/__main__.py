"""Compare two handwriting images or two folders of line crops locally."""
import argparse
import json
from zipfile import BadZipFile

import cv2 as cv

from .compare import compare, compare_contours


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("second")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--model", help="Override the bundled model with a folder containing vocab.npz and metric.npz")
    mode.add_argument("--contours", action="store_true", help="Cleaned contours only, no trained model")
    args = parser.parse_args()
    cv.setNumThreads(1)
    try:
        if args.contours:
            score = compare_contours(args.first, args.second)
            result = dict(method="contours-only", similarity=score)
        else:
            pair = compare(args.first, args.second, model=args.model)
            result = dict(method="two_view_50", similarity=pair.similarity,
                          contour=pair.contour, local=pair.local)
    except (OSError, EOFError, BadZipFile, ValueError, cv.error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
