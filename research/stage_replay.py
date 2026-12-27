"""Reconstruct the archived replay layout in an external, private directory."""
import argparse
import hashlib
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent


def entries(path):
    for line in path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(name)
        yield digest, name


def stage(artifacts, output):
    output = output.resolve()
    if output.is_relative_to(ROOT.parent) or output.exists():
        raise ValueError("Choose a new directory outside the source repository")
    sources = {}
    for manifest, root in [("original-artifacts", artifacts.resolve()), ("original-code", ROOT)]:
        for expected, name in entries(ROOT / "manifests" / (manifest + ".sha256")):
            path = (ROOT.parent if root == ROOT and name in {"LICENSE", ".gitattributes"} else root) / name
            if path.resolve() != path or not path.is_file():
                raise ValueError(f"Missing regular file {name}")
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Hash mismatch for {name}")
            sources[name] = path
    output.mkdir(mode=0o700, parents=True)
    for name, source in sources.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    print(f"Verified and staged {len(sources)} archived files in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.artifacts, args.output)
