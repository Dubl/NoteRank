"""Train both models from independently authorized IAM inputs on Linux."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from audit import ROOT, digest, require, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--primary-only", action="store_true",
                        help="Stop after fitting the two files needed for pair scoring")
    args = parser.parse_args()
    sources()
    study = ROOT / "supplement/study"
    out = args.output.resolve()
    require(not out.is_relative_to(ROOT.parent), "use a new directory outside this checkout")
    inputs = []
    for line in (study / "hashes.txt").read_text().splitlines():
        sha, name = line.split()
        path = (args.inputs / name).resolve()
        require(digest(path) == sha, name)
        inputs.append(path)
    out.mkdir(mode=0o700)
    for path in inputs:
        (out / path.name).symlink_to(path)
    for path in study.glob("*.py"):
        shutil.copyfile(path, out / path.name)

    def run(script, *args, threads=1):
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS=str(threads))
        subprocess.run([sys.executable, "-E", "-B", script, *args], cwd=out, env=env, check=True)

    for script in ("patches", "contours", "local", "vectors", "choose"):
        run(script + ".py")
    require(json.loads((out / "choice.json").read_text()) == "two_view_50",
            "different method selected, inspect development.csv before evaluation")
    if args.primary_only:
        for line in (study / "frozen.sha256").read_text().splitlines():
            sha, name = line.split()
            if name in ("metric.npz", "vocab.npz"):
                print(name, "exact" if digest(out / name) == sha else "differs from frozen version")
        return
    for script in ("test", "extra", "robust", "alt_test", "unseen", "absent",
                   "calibration", "verify", "audit"):
        run(script + ".py", threads=2 if script in ("robust", "alt_test", "calibration") else 1)
    run(ROOT / "supplement/export.py", "--study", out, "--output", out / "export")
    for line in (study / "frozen.sha256").read_text().splitlines():
        sha, name = line.split()
        print(name, "exact" if digest(out / name) == sha else "differs from frozen version")


if __name__ == "__main__":
    main()
