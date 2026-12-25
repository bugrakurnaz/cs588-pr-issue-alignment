"""Opt-in fresh generation using an isolated copy of the archived harness.

Planning is the default. --execute makes real model calls. Never overwrites
archived evidence or supplies human PRs/labels to the model. One case at a time;
an explicit all-case rerun cools for 180 seconds between cases.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request

from prepare_workspace import restore

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_IMAGE = 'sha256:0954eb3d9712909cca07991adaec51b54879366f0a174e19f8d8e3d343b94390'
load = lambda p: json.loads(p.read_text())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def stage(a, work, public_id):
    shutil.copytree(ROOT / 'archive/original-harness', work)
    envroot = work / 'agent-environment'
    case = load(ROOT / f'data/cohort/cases/{public_id}.json')
    cid = case['case_id']
    (envroot / 'sampling').mkdir()
    shutil.copyfile(ROOT / 'data/cohort/selected-60.json', envroot / 'sampling/selected-60.json')
    cases = envroot / 'campaign-v2/cases'
    cases.mkdir()
    (cases / f'{cid}.json').write_text(json.dumps(case, indent=2) + '\n')
    alterations = []
    # The post-generation finalizer's import-time pilot lookup is irrelevant to
    # arbitrary frozen cases; runtime.finalize supplies the actual output folder.
    adapter = envroot / 'frontier-pilot-20261127/adapter.py'
    text = adapter.read_text()
    text, n = re.subn(r'^CASES=.*$', 'CASES={}', text, count=1, flags=re.M)
    assert n == 1
    adapter.write_text(text)
    alterations.append('Remove unused import-time pilot lookup in execution copy only')
    for folder in ['frontier-60-v2','oss-codex-60-v1']:
        path = envroot / folder / 'launch.py'
        text = path.read_text().replace('/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex', str(a.codex))
        path.write_text(text)
    if a.node_repl:
        path = envroot / 'oss-codex-60-v1/launch.py'
        path.write_text(path.read_text().replace('/Applications/ChatGPT.app/Contents/Resources/cua_node/bin/node_repl', str(a.node_repl)))
    launcher = envroot / 'frontier-clean-20261127/launch.py'
    # Original accounts have config.toml; an empty one may be used only for OSS
    # through a separate home, never by modifying the operator's actual config.
    launcher.write_text(launcher.read_text().replace("dir='/private/tmp'", "dir=None"))
    alterations += ['Select explicit local Codex/node-repl executable paths', 'Use system temporary directory']
    if a.image != ORIGINAL_IMAGE:
        for path in envroot.rglob('*.py'):
            text = path.read_text()
            if ORIGINAL_IMAGE in text:
                path.write_text(text.replace(ORIGINAL_IMAGE, a.image))
        alterations.append('Use explicitly selected reconstruction image; differs from original image identity')
    if a.model == 'oss':
        cfg = load(ROOT / 'data/protocol/oss-campaign.json')
        (envroot / 'oss-codex-60-v1/campaign-config.json').write_text(json.dumps(cfg, indent=2) + '\n')
        (envroot / 'oss-codex-60-v1/.runtime').mkdir()
        (envroot / 'oss-codex-60-v1/.runtime/config.toml').write_text('')
        if cid in cfg['legacy_transport_cases']:
            version = ROOT / 'archive/transport-versions/transport-v1.py'
            if not version.is_file():
                raise FileNotFoundError('Original v1 transport is required for this recorded phase')
            shutil.copyfile(version, envroot / 'oss-codex-60-v1/transport.py')
            alterations.append('Select archived v1 tool transport for an original first-three case')
        services = envroot / 'oss-codex-60-v1/services.py'
        services.write_text(services.read_text().replace('/usr/local/bin/ollama', str(a.ollama)))
    # Download is explicit in --execute; checksum/tree checks precede inference.
    source = envroot / 'cache/campaign-v2-snapshots' / case['base_commit']
    source, snapshot = restore(public_id, source, a.archive, fetch=True)
    actual = subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'], text=True).strip()
    snapshot['starting_commit'] = actual
    manifests = envroot / 'campaign-v2/snapshots'
    manifests.mkdir()
    (manifests / (case['base_commit'] + '.json')).write_text(json.dumps(snapshot, indent=2) + '\n')
    (work / 'execution-copy-adaptations.json').write_text(json.dumps(alterations, indent=2) + '\n')
    return envroot, cid


def one(a, work, public_id):
    envroot, cid = stage(a, work, public_id)
    campaign = envroot / ('frontier-60-v2' if a.model == 'sol' else 'oss-codex-60-v1')
    # Imports are kept in a child interpreter so different cases have no module
    # state in common. Archived tools remain the model's only execution route.
    child = r'''
import json,os,pathlib,subprocess,sys
root=pathlib.Path(sys.argv[1]);campaign=pathlib.Path(sys.argv[2]);cid=sys.argv[3]
sys.path.insert(0,str(campaign))
from runtime import start,finalize
service_process=None
try:
 if campaign.name=='oss-codex-60-v1':
  import services
  services.start()
 out=start(cid)
 env=dict(os.environ,CS588_FRONTIER_OUT=str(out))
 try:
  with (out/'launcher.log').open('w') as f:
   p=subprocess.run([sys.executable,str(campaign/'launch.py'),'run'],env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1250)
  state=json.loads((out/'state.json').read_text())
  if state['status'] in ['prepared','working']:
   state['status']='agent_ended_without_finish';(out/'state.json').write_text(json.dumps(state,indent=2)+'\n')
 finally:
  finalize(out)
 if campaign.name=='oss-codex-60-v1':
  import local_backend
  local_backend.capture_requests(out)
 if p.returncode:
  raise RuntimeError('Launcher failed; preserved attempt will not be retried: '+str(p.returncode))
 from audit import audit
 method=audit(out)
 if method['errors']:
  raise RuntimeError('Fresh method audit failed: '+','.join(method['errors']))
 print('Saved new attempt:',out)
finally:
 if campaign.name=='oss-codex-60-v1' and (campaign/'service.json').exists():
  import local_backend
  local_backend.stop_services()
'''
    subprocess.run([sys.executable, '-c', child, str(work), str(campaign), cid], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', required=True, help='C001..C060 or all')
    ap.add_argument('--model', choices=['sol','oss'], required=True)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--image', default=ORIGINAL_IMAGE)
    ap.add_argument('--archive', type=Path, help='Optional pinned tar.gz for a single-case rerun')
    ap.add_argument('--codex', type=Path, default=shutil.which('codex'))
    ap.add_argument('--ollama', type=Path, default=shutil.which('ollama'))
    ap.add_argument('--node-repl', type=Path, default=os.environ.get('CODEX_NODE_REPL_PATH'))
    ap.add_argument('--allow-runtime-drift', action='store_true', help='Explicitly permit a different CLI binary/image; recorded as a new configuration')
    ap.add_argument('--execute', action='store_true', help='Authorize real model calls and source/dependency downloads')
    a = ap.parse_args()
    records = load(ROOT / 'data/cohort/case-map.json')
    public = {r['public_id'] for r in records}
    ordered = {r['case_id_OPERATOR_ONLY']:r['public_id'] for r in records}
    sample = load(ROOT / 'data/cohort/selected-60.json')
    ids = [ordered[r['case_id']] for r in sample['records']] if a.case == 'all' else [a.case]
    assert set(ids) <= public, 'Case must be in the frozen 60'
    if len(ids) > 1 and a.archive:
        raise ValueError('--archive is only for a single case')
    if not a.execute:
        print(json.dumps({'mode':'PLAN ONLY; no network or inference', 'cases':ids, 'model':a.model,
                          'limits':{'command_requests':40,'command_seconds':90,'task_seconds':900,'session_seconds':1100},
                          'concurrency':1,'cooldown_seconds':180,'image':a.image,
                          'requirements':'Compatible Codex CLI; Docker; Sol account/model access, or Ollama + matching OSS digest and Codex node_repl runtime'}, indent=2))
        return
    if not a.output or a.output.exists():
        raise ValueError('--execute requires a fresh --output directory')
    if not a.codex or not Path(a.codex).is_file():
        raise FileNotFoundError('Supply a compatible --codex binary')
    expected = load(ROOT / 'data/protocol/oss-campaign.json')['codex_binary_sha256'] if a.model == 'oss' else None
    actual = hashlib.sha256(Path(a.codex).read_bytes()).hexdigest()
    if (expected is None or actual != expected or a.image != ORIGINAL_IMAGE) and not a.allow_runtime_drift:
        raise ValueError('CLI/image identity differs or cannot be verified (Sol CLI digest was not archived). Explicitly acknowledge --allow-runtime-drift')
    subprocess.run(['docker','image','inspect',a.image], stdout=subprocess.DEVNULL, check=True)
    if a.model == 'oss':
        if not a.ollama or not a.node_repl:
            raise ValueError('OSS requires --ollama and --node-repl; see REPRODUCING.md')
        with urllib.request.urlopen('http://127.0.0.1:11434/api/tags',timeout=10) as r:
            tags = json.load(r)['models']
        expected_digest = load(ROOT / 'data/protocol/oss-campaign.json')['model_digest']
        assert any(m['name']=='gpt-oss:20b' and m['digest']==expected_digest for m in tags), 'OSS digest mismatch'
    a.output = a.output.resolve()
    if a.output.is_relative_to((ROOT/'data').resolve()) or a.output.is_relative_to((ROOT/'archive').resolve()):
        raise ValueError('Output cannot be inside frozen artifacts')
    a.output.mkdir(parents=True)
    (a.output / 'rerun-configuration.json').write_text(json.dumps({'model':a.model,'cases':ids,'codex_sha256':actual,
        'original_codex_sha256':expected,'image':a.image,'runtime_drift_permitted':a.allow_runtime_drift,
        'new_attempts_not_original_results':True},indent=2)+'\n')
    for i, public_id in enumerate(ids):
        one(a, a.output / public_id, public_id)
        if i + 1 < len(ids):
            print('Cooling for 180 seconds before the next case.', flush=True)
            time.sleep(180)


if __name__ == '__main__':
    main()
