"""Integrity/privacy and relocated offline-reproduction checks; no model calls."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
IGNORED = {'.git', 'generated', '__pycache__', '.venv'}
ALLOWED_MARKDOWN = {
    'README.md', 'REPRODUCING.md', 'PROTOCOL.md', 'results/RESULTS.md',
    'validation/VERIFICATION.md',
    'archive/original-harness/agent-environment/frontier-60-v2/ENVIRONMENT.md',
    'archive/original-harness/agent-environment/oss-codex-60-v1/ENVIRONMENT.md',
}


def files(root):
    return sorted(p for p in root.rglob('*') if p.is_file() and not any(x in IGNORED for x in p.relative_to(root).parts))


def hashes(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files(root)
            if p.name != 'CHECKSUMS.json'}


def scan(root):
    errors, checked, expanded = [], 0, 0
    patterns = {
        'private_key': re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----'),
        'github_token': re.compile(rb'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b'),
        'openai_token': re.compile(rb'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}\b'),
        'anthropic_token': re.compile(rb'\bsk-ant-[A-Za-z0-9_-]{25,}\b'),
        'aws_access_key': re.compile(rb'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b'),
        'huggingface_token': re.compile(rb'\bhf_[A-Za-z0-9]{30,}\b'),
        'slack_token': re.compile(rb'\bxox[baprs]-[A-Za-z0-9-]{20,}\b'),
        'account_home_path': re.compile(rb'/Users/[^/"\s]+/\.(?:codex|claude)(?:/|\b)'),
        'chat_marker': re.compile(rb'\x3csend_user_message_question_reply>|MEMORY_SUMMARY\s+BEGINS|my\s+dear\s+amigo',re.I),
    }
    forbidden_names = {'auth.json','.env','credentials.json','DISCUSSION.md','REVIEW_NOTES.md','EXPERIMENT_LOG.md'}
    def inspect(name, data):
        nonlocal checked
        checked += 1
        for kind, pattern in patterns.items():
            if pattern.search(data):
                errors.append({'path':name,'category':kind})
    for p in files(root):
        name = str(p.relative_to(root))
        if p.is_symlink():
            errors.append({'path':name,'category':'symlink'})
        if p.name in forbidden_names or p.suffix in {'.bundle','.pkl','.pickle','.tex','.ltx','.pyc'}:
            errors.append({'path':name,'category':'excluded_file_type'})
        if p.suffix == '.md' and name not in ALLOWED_MARKDOWN:
            errors.append({'path':name,'category':'nonessential_markdown_not_allowlisted'})
        if p.stat().st_size >= 100*1024**2:
            errors.append({'path':name,'category':'github_100MB_limit'})
        data = p.read_bytes()
        if p.suffix == '.xlsx':
            with zipfile.ZipFile(p) as z:
                assert z.testzip() is None
                for member in z.namelist():
                    if member.endswith(('.xml','.rels','.txt')):
                        inspect(name+'!'+member,z.read(member))
                        expanded += 1
        else:
            inspect(name,data)
        if p.suffix == '.json' and p.name != 'CHECKSUMS.json':
            obj = json.loads(data)
            def walk(v):
                if isinstance(v,dict):
                    if 'user_instruction' in v:
                        errors.append({'path':name,'category':'conversational_field'})
                    for x in v.values():
                        walk(x)
                elif isinstance(v,list):
                    for x in v:
                        walk(x)
            walk(obj)
    return dict(checked_contents=checked,expanded_workbook_parts=expanded,errors=errors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seal',action='store_true',help='Update package hashes after a deliberate export edit')
    ap.add_argument('--relocated',action='store_true',help='Reproduce from a separate copy with sockets blocked')
    ap.add_argument('--output',type=Path,default=ROOT/'generated/package-verification.json')
    a = ap.parse_args()
    if a.seal:
        (ROOT/'CHECKSUMS.json').write_text(json.dumps(hashes(ROOT),indent=2)+'\n')
    expected = json.loads((ROOT/'CHECKSUMS.json').read_text())
    assert hashes(ROOT) == expected, 'Package file set/hash drift; investigate before resealing'
    result = scan(ROOT)
    assert not result['errors'], json.dumps(result['errors'],indent=2)
    syntax = 0
    for p in files(ROOT):
        if p.suffix == '.py':
            ast.parse(p.read_text(),filename=str(p.relative_to(ROOT)))
            syntax += 1
    result.update(status='PASS',integrity_files=len(expected),python_files_parsed=syntax,
                  bytes=sum(p.stat().st_size for p in files(ROOT)),network_or_inference=False)
    if a.relocated:
        with tempfile.TemporaryDirectory(prefix='rq3-portability-') as tmp:
            tmp = Path(tmp)
            destination = tmp/'copied package with spaces'
            shutil.copytree(ROOT,destination,ignore=shutil.ignore_patterns(*IGNORED))
            output = tmp/'reproduced'
            child = '''import runpy,socket,sys
def blocked(*a,**k):raise RuntimeError("Network is disabled during replication smoke verification")
socket.socket=blocked
sys.path.insert(0,sys.argv[1]+"/scripts")
sys.argv=[sys.argv[1]+"/scripts/reproduce.py","--output",sys.argv[2]]
runpy.run_path(sys.argv[0],run_name="__main__")
'''
            env = {k:v for k,v in os.environ.items() if k not in {'PYTHONPATH','OPENAI_API_KEY','ANTHROPIC_API_KEY','GITHUB_TOKEN','GH_TOKEN'}}
            run = subprocess.run([sys.executable,'-c',child,str(destination),str(output)],cwd=tmp,env=env,text=True,capture_output=True)
            assert run.returncode == 0,run.stdout+'\n'+run.stderr
            result['relocated_offline_reproduction'] = json.loads(run.stdout)
            result['relocated_offline_reproduction']['output'] = '[temporary isolated output; removed after verification]'
            result['relocated_source_checksums_unchanged'] = hashes(destination) == expected
            assert result['relocated_source_checksums_unchanged']
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
