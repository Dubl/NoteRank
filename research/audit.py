"""Verify public sources and optionally replay the authorized December supplement."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
ZIP_SHA = "1817fc393a008b9885bafcc697bc5fd9ddd6dc2cfae9bccc8365c33c57dc4387"
MANIFEST = ROOT / "manifests/supplement.sha256"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources():
    hashes = {}
    for line in MANIFEST.read_text().splitlines():
        sha, name = line.split("  ", 1)
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, name)
        hashes[name] = sha
    require(len(hashes) == 37, "incomplete source manifest")
    paths = {name: ROOT / "supplement" / name for name in hashes}
    for name, path in paths.items():
        require(path.resolve() == path and digest(path) == hashes[name], name)
    print(f"PASS {len(paths)} source and configuration entries", flush=True)
    return hashes, paths


def stage(folder, archive, hashes, paths):
    require(digest(archive) == ZIP_SHA, "unexpected supplement ZIP digest")
    with zipfile.ZipFile(archive) as z:
        # The pinned ZIP supplies its complete manifest and private inputs.
        manifest = z.read("SHA256SUMS")
        full = {}
        for line in manifest.decode().splitlines():
            sha, name = line.split("  ", 1)
            require(not Path(name).is_absolute() and ".." not in Path(name).parts, name)
            full[name] = sha
        require(len(full) == 318 and hashes.items() <= full.items(), "manifest mismatch")
        for name, sha in full.items():
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if name in paths:
                shutil.copyfile(paths[name], target)
            else:
                with z.open(name) as src, target.open("xb") as out:
                    shutil.copyfileobj(src, out)
            require(digest(target) == sha, name)
    (folder / "SHA256SUMS").write_bytes(manifest)
    print("PASS 318 staged files", flush=True)


def run(cwd, *args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, "-E", "-B", *args], cwd=cwd, env=env, check=True)


def compare(a, b):
    with a.open() as left, b.open() as right:
        errors = []
        for i, (x, y) in enumerate(zip(csv.reader(left), csv.reader(right), strict=True)):
            require(len(x) == len(y) == 658 and x[0] == y[0], a.name)
            if i == 0:
                require(x == y, "column order")
                continue
            errors.extend(abs(float(s)-float(t)) for s, t in zip(x[1:], y[1:]))
    require(len(errors) == 99207 and all(math.isfinite(e) and e <= 1e-6 for e in errors), a.name)
    print(a.name, "maximum absolute error", max(errors))


def replay(folder, checkpoint):
    run(folder, "audit.py")
    run(folder, "original_gap.py")
    run(folder / "study", "audit.py")
    rank = folder / "historical/NoteRank-Frozen-Ranks.csv"
    original = digest(rank)
    run(rank.parent, "audit_ranks.py")
    require(digest(rank) == original, "historical ranks changed")
    if not checkpoint:
        return
    check = folder / "check"
    run(folder, "export.py", "--checkpoint", "results/pooled.npz", "--output", "check/results")
    run(folder, "audit.py", "--dir", "check/results", "--write")
    for name in ("audit.py", "diagnostics.py", "uncertainty.py", "historical/historical-ranks.csv"):
        (check / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(folder / name, check / name)
    for script in ("diagnostics.py", "uncertainty.py"):
        run(check, script)
    for name in ("truth", "leaders", "trials", "summary", "intervals", "gap-sweep", "distance-check"):
        path = Path("results") / (name + ".csv")
        require(digest(folder / path) == digest(check / path), name)
    for model in ("primary", "augmented"):
        path = Path("results") / (model + ".csv")
        compare(folder / path, check / path)
    print("PASS checkpoint and seven derived tables")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sources-only", action="store_true")
    group.add_argument("--zip", type=Path)
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--stage", type=Path, help="keep replay in a new private directory outside checkout")
    args = parser.parse_args()
    hashes, paths = sources()
    if args.sources_only:
        if args.stage or args.checkpoint:
            parser.error("replay requires --zip")
        return
    if args.stage:
        folder = args.stage.resolve()
        require(not folder.is_relative_to(ROOT.parent), "keep private data outside this checkout")
        folder.mkdir(mode=0o700)
        stage(folder, args.zip, hashes, paths)
        replay(folder, args.checkpoint)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            stage(Path(tmp), args.zip, hashes, paths)
            replay(Path(tmp), args.checkpoint)


if __name__ == "__main__":
    main()
