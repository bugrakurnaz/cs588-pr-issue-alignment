"""Reuse frontier source preparation/finalization without changing agent inputs."""
import importlib.util
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('frontier_runtime',HERE.parent/'frontier-60-v2/runtime.py')
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
core.HERE=HERE
IMAGE=core.IMAGE
Workspace=core.Workspace
MODEL='gpt-oss:20b'

def start(case_id):
    out=core.start(case_id)
    for name in ['state.json','configuration.json']:
        p=out/name;d=json.loads(p.read_text());d['requested_model']=MODEL
        if name=='configuration.json':
            d.update(transport_revision=json.loads((HERE/'campaign-config.json').read_text()).get('transport_revision','v1'),model=MODEL,effort='low',protocol_version='oss-codex-60-v1',comparison_protocol='frontier-60-v2',local_provider='ollama',context_length=65536)
        p.write_text(json.dumps(d,indent=2)+'\n')
    return out

def finalize(out):
    core.finalize(out)
