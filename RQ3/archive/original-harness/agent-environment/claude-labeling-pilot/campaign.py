#!/usr/bin/env python3
"""Additive 60 x 3 blinded labeling campaign; resumable, serial, OS-isolated."""
import argparse, concurrent.futures, datetime, fcntl, hashlib, json, os, pathlib, random, re, shutil, signal, subprocess, tempfile, time, urllib.request
import pilot
import response_parser

HERE = pilot.HERE
ROOT = pilot.ROOT
DATA = HERE/'campaign-60x3-v1'

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp'); pilot.save(tmp,d); tmp.replace(p)
def load(p): return json.loads(p.read_text())
def git(cwd,*args,input=None):
    return subprocess.run(['git','-C',str(cwd),*args],input=input,text=True,capture_output=True,check=True).stdout

def review_context(patch,full):
    """Fixed label-blind policy: full small files; +/-40 lines per old-file hunk.

    Issue and diff are never shortened. Mark omitted source explicitly; do not
    choose excerpts based on labels, condition or judgments about relevance.
    """
    result={}
    for name,text in full.items():
        lines=text.splitlines(keepends=True)
        if len(lines)<=240:
            result[name]=text; continue
        block=next((b for b in re.split(r'(?=^diff --git )',patch,flags=re.M) if re.search(r'^--- a/'+re.escape(name)+r'$',b,re.M)),None)
        ranges=[]
        for start,count in re.findall(r'^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@',block or '',re.M):
            lo=max(0,int(start)-1-40);hi=min(len(lines),int(start)-1+int(count or 1)+40)
            if ranges and lo<=ranges[-1][1]: ranges[-1]=(ranges[-1][0],max(hi,ranges[-1][1]))
            else:ranges.append((lo,hi))
        # Mode-only changes have no hunks; explicitly show first lines for identity.
        if not ranges:ranges=[(0,min(80,len(lines)))]
        result[name]=''.join(f'\n[Historical source excerpt: lines {lo+1}-{hi} of {len(lines)}; other lines omitted]\n'+''.join(lines[lo:hi]) for lo,hi in ranges)
    return result

def normalize(raw, snapshot, overrides=None):
    """Only temporary copy gets git writes; neither original snapshot nor patch changes."""
    context={}
    for name in re.findall(r'^--- a/(.+)$',raw,re.M):
        if overrides and name in overrides:
            context[name]=overrides[name]; continue
        p=(snapshot/name).resolve()
        if not p.is_relative_to(snapshot.resolve()): raise ValueError('unsafe source path')
        if not p.is_file():
            # A cached series can reference a file introduced in an earlier commit.
            if re.search(r'^diff --git a/'+re.escape(name)+r' b/'+re.escape(name)+r'\nnew file mode ',raw,re.M): continue
            raise FileNotFoundError(f'base source missing: {name}')
        context[name]=p.read_text()
    with tempfile.TemporaryDirectory(prefix='cs588-normalize-',dir='/private/tmp') as tmp:
        work=pathlib.Path(tmp)
        git(work,'init','--quiet')
        for name,text in context.items():
            p=work/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(text)
        git(work,'add','--all'); tree=git(work,'write-tree').strip()
        parts=re.split(r'(?=^From [a-f0-9]{40} Mon Sep 17 00:00:00 2001$)',raw,flags=re.M)
        for part in parts:
            if 'diff --git ' in part: git(work,'apply','--index','--whitespace=nowarn','-',input=part)
        normalized=git(work,'diff','--cached','--binary',tree,'--')
        assert normalized.strip(), 'Nonempty raw patch produces empty net diff'
    return normalized,context

def fetch_human(pr):
    p=DATA/'human-diffs'/f'{pr}.diff'
    if p.exists(): return
    url=f'https://github.com/huggingface/transformers/pull/{pr}.diff'
    req=urllib.request.Request(url,headers={'User-Agent':'CS588-reproducible-labeling-pilot'})
    with urllib.request.urlopen(req,timeout=60) as response:
        raw=response.read(12_000_001)
    if len(raw)>12_000_000 or not raw.startswith(b'diff --git '): raise ValueError(f'Invalid human diff {pr}')
    p.write_bytes(raw)
    save(p.with_suffix('.source.json'),{'url':url,'retrieved_at':now(),'sha256':pilot.digest(p),'note':'Net PR diff, not concatenated individual commit mbox patches'})

def prepare():
    DATA.mkdir(exist_ok=True)
    if (DATA/'manifest.json').exists():
        print('Manifest already frozen; use verify/run.'); return
    (DATA/'human-diffs').mkdir(exist_ok=True)
    a=ROOT/'agent-environment/frontier-60-v2/results'
    b=ROOT/'agent-environment/oss-codex-60-v1/results'
    # Use neutral ID mapping to freeze the existing exact 60, never the label-bearing sample file.
    ids=load(ROOT/'agent-environment/annotation-60/operator/packet-provenance.json')
    cases=sorted(x['case_id_OPERATOR_ONLY'] for x in ids)
    assert len(cases)==len(set(cases))==60
    prs={case:int(re.search(r'-pr-(\d+)-',case)[1]) for case in cases}
    fetch_errors=[]
    for pr in prs.values():
        try: fetch_human(pr)
        except Exception as e:
            fetch_errors.append({'pr':pr,'error':str(e),'fallback':'existing historical patch series, normalized to net diff'})
            if '429' in str(e): break
    save(DATA/'human-fetch-notes.json',fetch_errors)
    records=[]; errors=[]
    for case in cases:
        cfg=load(a/case/'configuration.json')
        snapshot=ROOT/'agent-environment/cache/campaign-v2-snapshots'/cfg['snapshot']['base_sha']
        issue=load(a/case/'issue.json')
        assert set(issue)=={'issue_title','issue_body','pre_pr_comments'}
        assert issue==load(b/case/'issue.json'), 'Issue mismatch'
        human=DATA/'human-diffs'/f'{prs[case]}.diff'
        if not human.exists(): human=ROOT/'agent-environment/cache/campaign-v2-web'/f'pr-{prs[case]}.patch'
        for condition,path in [('human',human),('gpt-6.1-sol',a/case/'implementation.patch'),('gpt-oss-20b-original',b/case/'implementation.patch')]:
            record={'case_OPERATOR_ONLY':case,'condition_OPERATOR_ONLY':condition,'source_path_OPERATOR_ONLY':str(path.relative_to(ROOT)),'source_sha256':pilot.digest(path),'base_sha':cfg['snapshot']['base_sha']}
            raw=path.read_text()
            if not raw.strip():
                record['generation_outcome']='no_generated_patch'; records.append(record); continue
            overrides=None
            context_manifest=DATA/'human-context'/str(prs[case])/'manifest.json'
            if condition=='human' and context_manifest.exists():
                cm=load(context_manifest)
                overrides={f['path']:(context_manifest.parent/'files'/f['path']).read_text() for f in cm['files']}
                record['human_context_OPERATOR_ONLY']={'actual_diff_base':cm['actual_diff_base'],'manifest':str(context_manifest.relative_to(ROOT)),'manifest_sha256':pilot.digest(context_manifest)}
            try: patch,context=normalize(raw,snapshot,overrides)
            except Exception as e:
                errors.append({'case':case,'condition':condition,'error':str(e),'details':getattr(e,'stderr','')}); continue
            record['generation_outcome']='nonempty_patch'
            record['_packet']={'issue':issue,'patch':patch,'historical_source':review_context(patch,context)}
            records.append(record)
    save(DATA/'preparation-errors.json',errors)
    if errors: raise RuntimeError(f'{len(errors)} packet preparation errors; no campaign inference allowed')
    random.Random(20261221).shuffle(records)
    for i,r in enumerate(records,1):
        r['packet_id']=f'P{i:03}'
        if '_packet' in r:
            packet={'packet_id':r['packet_id'],**r.pop('_packet')}
            p=DATA/'packets'/(r['packet_id']+'.json'); save(p,packet)
            r['packet_sha256']=pilot.digest(p)
    (DATA/'prompt.txt').write_text((HERE/'prompt.txt').read_text()+'\nHistorical source policy: files up to 240 lines are supplied in full. Larger files are supplied as explicitly marked excerpts containing every changed old-file hunk plus 40 lines before and after, merging overlaps. Issue text, discussion and the entire diff are supplied without truncation. Omitted before-source lines are not deleted candidate code. If the supplied context genuinely prevents a decision, return unassessable with the reason. The same mechanical policy applies to every candidate.\n')
    shutil.copy2(HERE/'campaign.py',DATA/'campaign.py.frozen')
    shutil.copy2(HERE/'pilot.py',DATA/'pilot.py.frozen')
    save(DATA/'original-artifact-hashes.json',pilot.inventory())
    save(DATA/'manifest.json',{'created_at':now(),'seed':20261221,'model':'claude-sonnet-5-5','effort':'medium','source_context_policy':'full files <=240 lines; otherwise all old hunks +/-40 lines; complete issue and diff','prompt_sha256':pilot.digest(DATA/'prompt.txt'),'harness_sha256':{name:pilot.digest(HERE/name) for name in ['campaign.py','pilot.py']},'records':records,'scope':'same existing 60; three conditions; original OSS attempts only; no human votes or reference labels loaded'})
    save(DATA/'status.json',{'state':'prepared','updated_at':now(),'total_records':len(records)})
    print('Prepared',len(records),'records;',len(list((DATA/'packets').glob('*.json'))),'nonempty packets',flush=True)

def validate_answer(text,packet_id):
    answer,_=response_parser.extract(text,packet_id)
    assert answer['packet_id']==packet_id
    assert isinstance(answer['assessable'],bool)
    assert isinstance(answer['evidence'],list) and isinstance(answer['limitations'],list)
    assert all(isinstance(x,str) for x in answer['evidence']+answer['limitations'])
    if answer['assessable']:
        assert type(answer['missing']) is bool and type(answer['tangling']) is bool
        assert answer['label']=={(False,False):'Exact',(False,True):'Tangling',(True,False):'Missing',(True,True):'Tangling + Missing'}[(answer['missing'],answer['tangling'])]
    else: assert answer['label'] is None
    return answer

def progress(state,**extra):
    results=list((DATA/'results').glob('*.json'))
    counts={}
    for p in results:
        s=load(p)['status']; counts[s]=counts.get(s,0)+1
    save(DATA/'status.json',{'state':state,'updated_at':now(),'pid':os.getpid(),'accounted_records':len(results),'outcomes':counts,'total_records':180,**extra})

def run():
    manifest=load(DATA/'manifest.json')
    assert pilot.digest(DATA/'prompt.txt')==manifest['prompt_sha256']
    for name,digest in manifest['harness_sha256'].items():
        assert pilot.digest(HERE/name)==digest, 'Harness changed since freeze; requires documented protocol amendment'
    # Never use old successful smoke labels as campaign data.
    (DATA/'results').mkdir(exist_ok=True)
    lock=(DATA/'controller.lock').open('a+')
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: print('Controller already running; no duplicate launched.'); return
    status=load(DATA/'status.json')
    if status.get('retry_after_epoch',0)>time.time():
        print('Waiting for usage-limit cooldown; no request sent.'); return
    original=load(DATA/'original-artifact-hashes.json')
    assert all((ROOT/name).is_file() and pilot.digest(ROOT/name)==d for name,d in original.items()), 'Original artifacts changed before run'
    for r in manifest['records']:
        assert pilot.digest(ROOT/r['source_path_OPERATOR_ONLY'])==r['source_sha256'], 'Candidate source changed before run'
        if 'packet_sha256' in r:
            assert pilot.digest(DATA/'packets'/(r['packet_id']+'.json'))==r['packet_sha256'], 'Packet changed before run'
    work=pathlib.Path(tempfile.mkdtemp(prefix='cs588-claude-campaign-',dir='/private/tmp')); os.chmod(work,0o700)
    sb=work/'isolation.sb'; sb.write_text(pilot.profile(work))
    probe=subprocess.run(['/usr/bin/sandbox-exec','-f',str(sb),'/bin/cat',str(DATA/'manifest.json')],capture_output=True,text=True)
    assert probe.returncode!=0 and 'Operation not permitted' in probe.stderr, 'Read isolation failed'
    probe=subprocess.run(['/usr/bin/sandbox-exec','-f',str(sb),'/usr/bin/touch',str(ROOT/'.claude-isolation-probe')],capture_output=True,text=True)
    assert probe.returncode!=0 and 'Operation not permitted' in probe.stderr, 'Write isolation failed'
    env={k:v for k,v in os.environ.items() if k in {'HOME','PATH','USER','LOGNAME','SHELL','LANG'}}
    env.update(TMPDIR=str(work),DISABLE_AUTOUPDATER='1',CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1')
    cmd=['/usr/bin/sandbox-exec','-f',str(sb),shutil.which('claude'),'-p','--safe-mode','--setting-sources','','--tools','','--disable-slash-commands','--strict-mcp-config','--mcp-config','{"mcpServers":{}}','--no-chrome','--no-session-persistence','--permission-mode','dontAsk','--model',manifest['model'],'--effort',manifest['effort'],'--max-budget-usd','2','--output-format','json','--system-prompt',(DATA/'prompt.txt').read_text()]
    session=DATA/'controllers'/time.strftime('%Y%m%d-%H%M%S'); session.mkdir(parents=True)
    save(session/'invocation.json',cmd); shutil.copy2(sb,session/'isolation.sb')
    save(session/'isolation-checks.json',{'project_read_denied':True,'project_write_denied':True})
    progress('running')
    try:
        for r in manifest['records']:
            packet_id=r['packet_id']; result=DATA/'results'/(packet_id+'.json')
            if result.exists(): continue
            if r['generation_outcome']=='no_generated_patch':
                save(result,{'packet_id':packet_id,'status':'no_generated_patch','label':None,'recorded_at':now()}); continue
            p=DATA/'packets'/(packet_id+'.json'); assert pilot.digest(p)==r['packet_sha256']
            # Reuse a saved successful response interrupted only during parsing.
            # No extra model call and no selection between multiple judgments.
            saved=[]
            for saved_path in sorted((DATA/'attempts'/packet_id).glob('*/stdout.json')):
                try: prior=load(saved_path)
                except json.JSONDecodeError: continue
                if not prior.get('is_error') and prior.get('terminal_reason')=='completed' and 'result' in prior:
                    saved.append((saved_path,prior))
            if saved:
                assert len(saved)==1, 'Multiple saved successful judgments require manual protocol review'
                saved_path,response=saved[0]
                assert list(response.get('modelUsage',{}))==['claude-sonnet-5-5'] and response.get('num_turns')==1
                answer=validate_answer(response['result'],packet_id)
                _,parse_info=response_parser.extract(response['result'],packet_id)
                save(result,{'packet_id':packet_id,'status':'labeled' if answer['assessable'] else 'unassessable','assessment':answer,'attempt':str(saved_path.parent.relative_to(DATA)),'recorded_at':now(),'recovered_saved_response':True,'parsing':parse_info})
                print(packet_id,answer['label'],'(saved response recovered; no new request)',flush=True)
                progress('running')
                continue
            attempt=DATA/'attempts'/packet_id/time.strftime('%Y%m%d-%H%M%S'); attempt.mkdir(parents=True)
            progress('running',current_packet=packet_id)
            start=time.monotonic()
            proc=subprocess.Popen(cmd,cwd=work,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
            try: stdout,stderr=proc.communicate(p.read_text(),timeout=300)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                try: stdout,stderr=proc.communicate(timeout=5)
                except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL); stdout,stderr=proc.communicate()
                (attempt/'stdout.txt').write_text(stdout); (attempt/'stderr.txt').write_text(stderr)
                progress('environment_error',current_packet=packet_id,reason='timeout; no automatic retry'); return
            (attempt/'stdout.json').write_text(stdout); (attempt/'stderr.txt').write_text(stderr)
            save(attempt/'process.json',{'exit_code':proc.returncode,'seconds':time.monotonic()-start,'recorded_at':now()})
            response=json.loads(stdout) if stdout.strip().startswith('{') else {}
            error=proc.returncode!=0 or response.get('is_error')
            if error:
                message=str(response.get('result',''))+' '+stderr
                if re.search(r'usage.limit|rate.limit|limit.reached|limit.exceeded|hit your limit|resets|429',message,re.I):
                    # Conservative: at most one retry per hour, never change account/model.
                    progress('waiting_usage_limit',current_packet=packet_id,retry_after_epoch=time.time()+3600,reason=message[:1000]); return
                progress('authentication_error' if '401' in str(response) else 'environment_error',current_packet=packet_id,reason=message[:1000]); return
            assert list(response.get('modelUsage',{}))==['claude-sonnet-5-5'], 'Unexpected model, stop'
            assert response.get('num_turns')==1, 'Unexpected tool/multiple-turn activity'
            answer=validate_answer(response['result'],packet_id)
            _,parse_info=response_parser.extract(response['result'],packet_id)
            save(result,{'packet_id':packet_id,'status':'labeled' if answer['assessable'] else 'unassessable','assessment':answer,'attempt':str(attempt.relative_to(DATA)),'recorded_at':now(),'parsing':parse_info})
            print(packet_id,answer['label'],flush=True)
            progress('running')
            time.sleep(3)
        progress('complete_pending_independent_verification')
    except BaseException as e:
        progress('environment_error',reason=f'{type(e).__name__}: {e}')
        raise
    finally:
        original=load(DATA/'original-artifact-hashes.json')
        changed=[name for name,d in original.items() if not (ROOT/name).exists() or pilot.digest(ROOT/name)!=d]
        save(session/'preservation.json',{'unchanged':not changed,'files_checked':len(original),'changed':changed,'verified_at':now()})
        if changed: raise RuntimeError('Original artifact preservation check failed')

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['prepare','run','status']); args=ap.parse_args()
    if args.action=='prepare': prepare()
    elif args.action=='run': run()
    else: print((DATA/'status.json').read_text())
