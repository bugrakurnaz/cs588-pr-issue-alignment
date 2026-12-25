#!/usr/bin/env python3
"""Bounded, blinded Claude CLI smoke test. No original artifacts are mutated."""
import argparse, hashlib, json, os, pathlib, re, shutil, signal, subprocess, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOME = pathlib.Path.home()
LABELS = ['Exact', 'Tangling', 'Missing', 'Tangling + Missing']

def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inventory():
    # Hash original result/control files and reviewer returns, never send them to Claude.
    files = []
    for rel in ['agent-environment/frontier-60-v2/results', 'agent-environment/oss-codex-60-v1/results', 'agent-environment/oss-env-repeats-v1/results', 'reviewer-returns', 'outputs/annotation-60-20261128']:
        for p in (ROOT / rel).rglob('*'):
            if p.is_file() and not p.is_symlink() and 'node_modules' not in p.parts and p.suffix in {'.json','.jsonl','.patch','.xlsx','.html','.md','.txt'}:
                files.append(p)
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}

def profile(work):
    # Claude can use its installed binary, subscription/keychain and network transport.
    # Every project/Downloads/Desktop read is denied; writes only to private run dir
    # and Claude's own application state. No model tools are exposed.
    quoted = lambda p: json.dumps(str(p))
    blocked = [ROOT, HOME/'Documents', HOME/'Downloads', HOME/'Desktop', HOME/'.codex']
    text = '(version 1)\n(allow default)\n'
    for p in blocked:
        text += f'(deny file-read* file-write* (subpath {quoted(p)}))\n'
    text += '(deny file-write*)\n'
    for p in [work, HOME/'.claude']:
        text += f'(allow file-write* (subpath {quoted(p)}))\n'
    text += f'(allow file-write* (literal {quoted(HOME/".claude.json")}))\n'
    text += '(allow file-write* (literal "/dev/null"))\n'
    return text

def synthetic():
    issue = {'issue_title':'Correct greet and farewell', 'issue_body':'Make greet() return "hello" and farewell() return "goodbye". No other behavior changes requested.', 'pre_pr_comments':[]}
    base = 'def greet():\n    return "hi"\n\ndef farewell():\n    return "bye"\n\nCOLOR = "blue"\n'
    packets = []
    for i, (missing, tangling) in enumerate([(False,False),(False,True),(True,False),(True,True)],1):
        patch = 'diff --git a/greetings.py b/greetings.py\n--- a/greetings.py\n+++ b/greetings.py\n@@ -1,7 +1,7 @@\n def greet():\n-    return "hi"\n+    return "hello"\n \n def farewell():\n'
        patch += '     return "bye"\n' if missing else '-    return "bye"\n+    return "goodbye"\n'
        patch += ' \n'
        patch += '-COLOR = "blue"\n+COLOR = "red"\n' if tangling else ' COLOR = "blue"\n'
        packets.append({'packet_id':f'S{i:03}', 'issue':issue, 'patch':patch, 'historical_source':{'greetings.py':base}})
    return packets

def real_packets():
    a = ROOT/'agent-environment/frontier-60-v2/results'
    b = ROOT/'agent-environment/oss-codex-60-v1/results'
    # Mechanical smoke-only selection: smallest combined nonempty diff; no labels read.
    cases = sorted((p.stat().st_size+(b/p.parent.name/p.name).stat().st_size,p.parent.name) for p in a.glob('*/implementation.patch') if p.stat().st_size and (b/p.parent.name/p.name).exists() and (b/p.parent.name/p.name).stat().st_size)
    _, case = cases[0]
    packets, mapping = [], []
    # Reverse source order deliberately; neutral packet IDs only are model-visible.
    for i, (generator, folder) in enumerate([('oss-original60',b),('frontier60',a)],1):
        source = folder/case
        issue = json.loads((source/'issue.json').read_text())
        assert set(issue) == {'issue_title','issue_body','pre_pr_comments'}
        patch = (source/'implementation.patch').read_text()
        cfg = json.loads((source/'configuration.json').read_text())
        snapshot = ROOT/'agent-environment/cache/campaign-v2-snapshots'/cfg['snapshot']['base_sha']
        context = {}
        for name in re.findall(r'^--- a/(.+)$',patch,re.M):
            path = (snapshot/name).resolve()
            if not path.is_relative_to(snapshot.resolve()):
                raise ValueError('unsafe diff path')
            if not path.is_file():
                raise FileNotFoundError(f'Historical context unavailable: {name}; no inference allowed')
            context[name] = path.read_text()
        packet = {'packet_id':f'R{i:03}', 'issue':issue, 'patch':patch, 'historical_source':context}
        packets.append(packet)
        mapping.append({'packet_id':packet['packet_id'],'generator_OPERATOR_ONLY':generator,'case_OPERATOR_ONLY':case,'patch_sha256':digest(source/'implementation.patch')})
    return packets, mapping

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-smoke', action='store_true', help='Authorize exactly six bounded CLI requests; otherwise prepare/verify only')
    args = ap.parse_args()
    out = HERE/'runs'/time.strftime('%Y%m%d-%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(HERE/'pilot.py',out/'pilot.py.frozen')
    shutil.copy2(HERE/'prompt.txt',out/'prompt.txt.frozen')
    work = pathlib.Path(tempfile.mkdtemp(prefix='cs588-claude-',dir='/private/tmp'))
    os.chmod(work,0o700)
    save(out/'location.json',{'private_workdir':str(work)})
    before = inventory(); save(out/'original-artifact-hashes-before.json', before)
    sb = work/'isolation.sb'; sb.write_text(profile(work))
    shutil.copy2(sb,out/'isolation.sb')
    # Real deny checks, no model involved. Require denied reads/writes + allowed cwd read.
    canary = work/'canary'; canary.write_text('allowed')
    probes = []
    for path in [ROOT/'RQ3-WRITING-PLAN.md', HOME/'Documents', HOME/'Downloads', HOME/'Desktop', HOME/'.codex']:
        cp = subprocess.run(['/usr/bin/sandbox-exec','-f',str(sb),'/bin/cat',str(path)],capture_output=True,text=True)
        probes.append({'path':str(path),'read_denied':cp.returncode != 0 and 'Operation not permitted' in cp.stderr})
    cp = subprocess.run(['/usr/bin/sandbox-exec','-f',str(sb),'/usr/bin/touch',str(ROOT/'.claude-isolation-probe')],capture_output=True,text=True)
    probes.append({'project_write_denied':cp.returncode != 0 and 'Operation not permitted' in cp.stderr})
    cp = subprocess.run(['/usr/bin/sandbox-exec','-f',str(sb),'/bin/cat',str(canary)],capture_output=True,text=True)
    probes.append({'private_packet_read_allowed':cp.returncode == 0 and cp.stdout == 'allowed'})
    save(out/'isolation-checks.json',probes)
    assert all(all(v is True for k,v in p.items() if k != 'path') for p in probes), 'Isolation check failed; no model launched'
    real, mapping = real_packets()
    packets = synthetic()+real
    save(out/'operator-provenance.json',mapping)
    save(out/'packets.json',packets)
    prompt = (HERE/'prompt.txt').read_text()
    save(out/'protocol.json',{'model_requested':'claude-sonnet-5-5','effort':'medium','cli_version':subprocess.check_output(['claude','--version'],text=True).strip(),'prompt_sha256':digest(HERE/'prompt.txt'),'requests_max':6,'per_request_timeout_seconds':180,'tools':[],'original_oss_attempts_only':True,'max_budget_usd_per_request':1,'safe_mode':True,'selection':'smallest combined nonempty diff, smoke only; no labels read'})
    try:
        if args.run_smoke:
            env = {k:v for k,v in os.environ.items() if k in {'HOME','PATH','USER','LOGNAME','SHELL','TMPDIR','LANG'}}
            env['TMPDIR'] = str(work)
            env['DISABLE_AUTOUPDATER'] = '1'
            env['CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC'] = '1'
            for packet in packets:
                cmd = ['/usr/bin/sandbox-exec','-f',str(sb),shutil.which('claude'),'-p','--safe-mode','--setting-sources','','--tools','','--disable-slash-commands','--strict-mcp-config','--mcp-config','{"mcpServers":{}}','--no-chrome','--no-session-persistence','--permission-mode','dontAsk','--model','claude-sonnet-5-5','--effort','medium','--max-budget-usd','1','--output-format','json','--system-prompt',prompt]
                save(out/'invocation.json',cmd)
                start = time.monotonic()
                proc = subprocess.Popen(cmd,cwd=work,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
                try:
                    stdout,stderr = proc.communicate(json.dumps(packet),timeout=180)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try: stdout,stderr = proc.communicate(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL); stdout,stderr = proc.communicate()
                    raise RuntimeError('Claude timeout; stopped smoke, no retry')
                (out/(packet['packet_id']+'.stdout.json')).write_text(stdout)
                (out/(packet['packet_id']+'.stderr.txt')).write_text(stderr)
                save(out/(packet['packet_id']+'.process.json'),{'exit_code':proc.returncode,'seconds':time.monotonic()-start})
                if proc.returncode:
                    raise RuntimeError(f'Claude failed on {packet["packet_id"]}; see private output; no automatic retry')
                response = json.loads(stdout)
                if response.get('is_error'): raise RuntimeError('Claude reported error')
                answer = response['result'].strip()
                if answer.startswith('```'): answer = re.sub(r'^```(?:json)?\s*|\s*```$','',answer)
                answer = json.loads(answer)
                assert answer['packet_id'] == packet['packet_id']
                assert answer['label'] in LABELS+[None]
                assert answer['assessable'] == (answer['label'] is not None)
                if answer['assessable']:
                    assert answer['label'] == {(False,False):'Exact',(False,True):'Tangling',(True,False):'Missing',(True,True):'Tangling + Missing'}[(answer['missing'],answer['tangling'])]
                save(out/(packet['packet_id']+'.label.json'),answer)
                print(packet['packet_id'],answer['label'],flush=True)
    finally:
        after = inventory(); save(out/'original-artifact-hashes-after.json',after)
        save(out/'preservation.json',{'unchanged':before==after,'files_checked':len(before),'scope':'result/control text and structured files, patches, reviewer workbooks and packets; bundles excluded'})
        assert before == after, 'Original artifacts changed during smoke'
    print('Artifacts:',out,flush=True)

if __name__ == '__main__':
    main()
