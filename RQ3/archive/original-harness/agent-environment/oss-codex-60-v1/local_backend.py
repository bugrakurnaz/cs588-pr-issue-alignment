"""Local-model identity, serialization, cooling and environment readiness gates."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import urllib.request
HERE=Path(__file__).resolve().parent
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def api(port,path,body=None):
    req=urllib.request.Request(f'http://127.0.0.1:{port}'+path,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json'})
    with OPENER.open(req,timeout=40) as r:return json.load(r)

def guard(config):
    cli=Path('/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex')
    assert hashlib.sha256(cli.read_bytes()).hexdigest()==config['codex_binary_sha256'],'Codex binary changed during campaign'
    assert not api(11434,'/api/ps')['models'],'User Ollama has a loaded model; avoid overlapping workloads'
    assert not api(11435,'/api/ps')['models'],'Experiment model unexpectedly loaded before next case'
    model=next(x for x in api(11435,'/api/tags')['models'] if x['name']=='gpt-oss:20b')
    assert model['digest']==config['model_digest'],'Model digest drift'
    assert shutil.disk_usage(HERE).free>25*1024**3,'Less than 25 GiB free; pause queue'
    api(11436,'/health')

def unload():
    try:
        api(11435,'/api/generate',{'model':'gpt-oss:20b','keep_alive':0,'stream':False})
        for _ in range(15):
            if not api(11435,'/api/ps')['models']:return
            time.sleep(1)
        raise RuntimeError('Model failed to unload')
    except Exception:
        # Never conceal an unload failure from the normal campaign path.
        raise

def snapshot(path):
    data={'at':time.time(),'user_ollama_models':api(11434,'/api/ps')['models'],'experiment_models':api(11435,'/api/ps')['models'],'free_disk_bytes':shutil.disk_usage(HERE).free}
    for name,args in [('memory_pressure',['memory_pressure','-Q']),('swap',['sysctl','vm.swapusage'])]:
        p=subprocess.run(args,capture_output=True,text=True,timeout=10);data[name]=p.stdout.strip()
    Path(path).write_text(json.dumps(data,indent=2)+'\n')

class BackendAttemptFailure(RuntimeError):
    pass

def capture_requests(out):
    invocation=json.loads((out/'invocation.json').read_text())
    rows=[json.loads(s) for s in (HERE/'transport-requests.jsonl').read_text().splitlines()]
    rows=[r for r in rows if invocation['started_at']<=r['at']<=invocation['ended_at']]
    (out/'backend-requests.json').write_text(json.dumps(rows,indent=2)+'\n')
    assert rows and all(r.get('message_texts_preserved') and r.get('model_facing_tools')==['bash','finish'] and r['model']=='gpt-oss:20b' and r['reasoning']=={'effort':'low'} for r in rows),'Backend identity, text or tool invariant failure'
    if any(not r.get('success') for r in rows):
        # A late HTTP failure terminates this attempt, never retries inference.
        # A total startup failure or invariant breach still stops the queue.
        failures=[r for r in rows if not r.get('success')]
        if any(r.get('success') for r in rows) and all('HTTPError:' in r.get('error','') for r in failures):
            raise BackendAttemptFailure('Local backend HTTP error interrupted this attempt; no retry')
        raise RuntimeError('Backend startup/protocol failure')
    assert all({t['name'] for t in r['tools']}<= {'exec','wait'} for r in rows),'Unexpected host tools offered'

def approve_readiness(progress):
    reports=[]
    gate=json.loads((HERE/'campaign-config.json').read_text()).get('readiness_gate_after',3)
    cohort=progress['records'][gate-3:gate]
    assert len(cohort)==3,'Three new environment validation cases required'
    for record in cohort:
        out=HERE/'results'/record['case_id'];method=json.loads((out/'method-audit.json').read_text())
        assert not method['errors'],'Method/isolation/transport failure blocks continuation'
        ledger=[json.loads(s) for s in (out/'gateway-requests.jsonl').read_text().splitlines()] if (out/'gateway-requests.jsonl').exists() else []
        # Empty candidates are valid model outcomes. Gate on functioning execution,
        # isolation, exact input and transport, never on whether a fix is correct.
        reports.append({'case_id':record['case_id'],'method_errors':method['errors'],'backend_error':record.get('backend_error'),'container_commands':sum(x['command_executed'] for x in ledger),'summary':record['summary']})
    assert all(not r['method_errors'] for r in reports),'All three new method audits must pass'
    assert any(r['container_commands'] for r in reports),'No evidence of functioning model tools'
    report={'approved_at':time.time(),'basis':'Synthetic edit/test plus finish smoke, deterministic transport checks, and three actual method/isolation audits. No semantic or alignment grading. Continuation already authorized.','cases':reports}
    (HERE/'READINESS-APPROVED.json').write_text(json.dumps(report,indent=2)+'\n')

def stop_services():
    unload()
    service=json.loads((HERE/'service.json').read_text())
    for key in ['transport_pid','pid']:
        try:os.kill(service[key],signal.SIGTERM)
        except ProcessLookupError:pass
