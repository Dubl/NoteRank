#!/usr/bin/env bash
# Run from this supplement. No downloads or writes to the supplied study.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
INPUT="$(cd "${1:?Supply directory of three authorized IAM inputs}" && pwd)"
MODE=${2:-frozen}
case "$MODE" in frozen|refit) ;; *) echo 'Use frozen or refit' >&2;exit 2;; esac
WORK=${3:-"$ROOT/run-$MODE"}
mkdir "$WORK"
cd "$WORK"
cp "$ROOT"/study/{*.py,requirements.txt,hashes.txt,frozen.sha256,choice.json,vocab.npz,metric.npz,robust.npz} .
for file in forms.txt train-00000-of-00002.parquet train-00001-of-00002.parquet; do ln -s "$INPUT/$file" "$file"; done
sha256sum -c hashes.txt
sha256sum -c frozen.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python patches.py
python contours.py
if [[ "$MODE" == refit ]];then python local.py;fi
python vectors.py
if [[ "$MODE" == refit ]];then python choose.py;fi
python test.py
python extra.py
if [[ "$MODE" == refit ]];then OPENBLAS_NUM_THREADS=2 python robust.py;fi
OPENBLAS_NUM_THREADS=2 python alt_test.py
python unseen.py
python absent.py
OPENBLAS_NUM_THREADS=2 python calibration.py
python verify.py
python audit.py
python "$ROOT/export.py" --study "$PWD" --output "$PWD/export"
python "$ROOT/audit.py" --dir "$PWD/export" --write
sha256sum -c frozen.sha256 || echo "Inspect refit hash differences" >&2
for file in *.csv;do if [[ -f "$ROOT/study/$file" ]]; then cmp "$file" "$ROOT/study/$file" || echo "Review $file" >&2;fi;done
