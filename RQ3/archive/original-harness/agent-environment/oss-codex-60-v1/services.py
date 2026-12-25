"""Start/stop our own single-model loopback services; never alter user Ollama."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request
HERE=Path(__file__).resolve().parent

def get(url):
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url,timeout=3) as r:return json.load(r)

def start():
    assert not get('http://127.0.0.1:11434/api/ps')['models'],'Another model is loaded in user Ollama'
    # Retire only the previously recorded service owned by this experiment.
    if (HERE/'service.json').exists():
        old=json.loads((HERE/'service.json').read_text())
        for key in ['pid','transport_pid']:
            pid=old.get(key)
            if not pid:continue
            # Never trust a stale PID from another boot or checkout.
            command=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True).stdout.strip()
            if key=='transport_pid':
                owned=str(HERE/'transport.py') in command
            else:
                listener=subprocess.run(['lsof','-a','-p',str(pid),'-iTCP:11435','-sTCP:LISTEN','-t'],capture_output=True,text=True).stdout.split()
                owned=command.endswith('ollama serve') and str(pid) in listener
            if owned:
                try:os.kill(pid,signal.SIGTERM)
                except ProcessLookupError:pass
        time.sleep(2)
    env=dict(os.environ,OLLAMA_HOST='127.0.0.1:11435',OLLAMA_NUM_PARALLEL='1',OLLAMA_MAX_LOADED_MODELS='1',OLLAMA_CONTEXT_LENGTH='65536',OLLAMA_NO_CLOUD='1',OLLAMA_KEEP_ALIVE='5m')
    with (HERE/'ollama-service.log').open('a') as f:backend=subprocess.Popen(['/usr/local/bin/ollama','serve'],env=env,stdout=f,stderr=f,start_new_session=True)
    with (HERE/'transport.log').open('a') as f:transport=subprocess.Popen([sys.executable,str(HERE/'transport.py')],stdout=f,stderr=f,start_new_session=True)
    (HERE/'service.json').write_text(json.dumps({'pid':backend.pid,'transport_pid':transport.pid,'status':'starting'},indent=2)+'\n')
    for _ in range(40):
        assert backend.poll() is None and transport.poll() is None,'Local service exited'
        try:
            get('http://127.0.0.1:11435/api/version');get('http://127.0.0.1:11436/health');break
        except Exception:time.sleep(1)
    else:raise RuntimeError('Local services failed readiness')
    record=dict(pid=backend.pid,transport_pid=transport.pid,host='http://127.0.0.1:11435',transport='http://127.0.0.1:11436',num_parallel=1,max_loaded_models=1,context_length=65536,cloud_disabled=True,keep_alive='5m')
    (HERE/'service.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
if __name__=='__main__':start()
