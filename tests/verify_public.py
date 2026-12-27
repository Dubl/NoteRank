"""Fail closed if an unreviewed file type appears in source or Git history."""
from pathlib import Path
import subprocess
import re
import sys

ROOT=Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def inspect(name, content):
    path=Path(name)
    if name.removeprefix("research/") not in {"supplement/reproduce.sh","supplement/metadata/replay-pins.txt",
                    "manifests/supplement-sources.txt"} and path.name not in {"LICENSE",".gitattributes",".gitignore","SHA256SUMS",
                         "requirements.txt","sources.txt","hashes.txt"} and path.suffix not in {
                             ".py",".js",".md",".sha256"}:
        raise ValueError(f"Unreviewed file type: {name}")
    if b"\0" in content or len(content)>250000:
        raise ValueError(f"Unexpected binary or large file: {name}")
    text=content.decode("utf-8")
    if re.search(r"(?:gh[pousr]_[a-zA-Z0-9]{24,}|github_pat_[a-zA-Z0-9_]{30,}|"
                 r"[?&]sig=[a-zA-Z0-9%]{12,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
                 r"data:[^,]{0,50};base64,[A-Za-z0-9+/]{80,}|[A-Za-z0-9+/]{500,})",text):
        raise ValueError(f"Credential or encoded payload indicator: {name}")


def check_tree(tree):
    for item in git("ls-tree","-rz",tree).split(b"\0"):
        if not item:
            continue
        meta,name=item.split(b"\t",1)
        mode,kind,oid=meta.split()
        if kind!=b"blob" or mode not in (b"100644",b"100755"):
            raise ValueError(name)
        inspect(name.decode(),git("cat-file","blob",oid.decode()))


if __name__=="__main__":
    if "--index" in sys.argv:
        check_tree(git("write-tree").decode().strip())
    else:
        for commit in git("rev-list","HEAD").decode().split():
            check_tree(commit)
    print("PASS source file and history checks")
