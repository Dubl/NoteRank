"""Compare a fresh training run to archived model and CSV bytes. Supply path to run directory."""
import hashlib,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
study=root/'study'
run=Path(sys.argv[1])
for p in sorted([*study.glob('*.csv'),*study.glob('*.npz'),study/'choice.json']):
 h=hashlib.sha256(p.read_bytes()).hexdigest()
 match=hashlib.sha256((run/p.name).read_bytes()).hexdigest()==h
 print(p.name,h,'IDENTICAL' if match else 'DIFFERENT')
