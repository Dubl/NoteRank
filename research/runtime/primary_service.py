"""Stateless opt-in comparison, separate from volunteer study intake."""
from collections import deque
from pathlib import Path
from threading import Lock
import os, json, sys, subprocess, time
from flask import abort, request

ROOT=Path(__file__).resolve().parent
python=sys.executable
slot=Lock()
starts=deque()
limit=1+2*(4+1200**2)

def compare():
    origin=os.getenv('PUBLIC_ORIGIN') or request.host_url.rstrip('/')
    if request.headers.get('Origin')!=origin or request.headers.get('X-NoteRank-Consent')!='primary-once-v1':
        abort(403)
    if request.mimetype!='application/octet-stream':
        abort(415)
    request.max_content_length=limit
    if not request.content_length or request.content_length>limit:
        abort(413)
    data=request.get_data(cache=False)
    if data[:1] not in (b'\x01',b'\x02') or len(data)<6405:
        abort(400)
    if not slot.acquire(False):
        abort(429)
    try:
        now=time.monotonic()
        while starts and starts[0]<now-60:
            starts.popleft()
        if len(starts)>=12:
            abort(429)
        starts.append(now)
        env={k:os.environ[k] for k in ('PATH','LD_LIBRARY_PATH','PYTHONPATH','VIRTUAL_ENV') if k in os.environ}
        env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENCV_OPENCL_RUNTIME='disabled')
        try:
            proc=subprocess.run([python,'-B',ROOT/'primary_worker.py'],input=data,
                                stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,env=env,timeout=22)
        except (OSError,subprocess.TimeoutExpired):
            abort(503)
        if proc.returncode==2:
            abort(422)
        if proc.returncode:
            abort(503)
        return json.loads(proc.stdout)
    finally:
        slot.release()
