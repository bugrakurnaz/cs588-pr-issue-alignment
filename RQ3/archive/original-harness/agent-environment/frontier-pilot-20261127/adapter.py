"""Account-backed Codex pilot bridge. Never invokes an LLM itself."""
import argparse,json,sys,time,hashlib,subprocess,shlex,fcntl
from pathlib import Path
HERE=Path(__file__).resolve().parent
V2=HERE.parent/'campaign-v2';sys.path.insert(0,str(V2))
from prepare import prepare
from dependencies import ensure
from workspace import Workspace
from native_agent import shell,dump,SYSTEM
from verification import verify
CASES={f'case-{i:03d}':next((V2/'cases').glob(f'pair-{i:03d}-*.json')) for i in [1,3,4]}
IMAGE='sha256:0954eb3d9712909cca07991adaec51b54879366f0a174e19f8d8e3d343b94390'
def folder(key):
 if key not in CASES:raise ValueError('Unplanned case')
 return HERE/'results'/key

def workspace(state,out):
 w=Workspace.__new__(Workspace)
 for k in ['container','volume','dependency_volume','image','writable']:setattr(w,k,state[k])
 w.output=out;return w

def start(key):
 out=folder(key)
 if out.exists():raise FileExistsError('Attempt exists; refusing performance retry')
 case=json.loads(CASES[key].read_text());source,snapshot=prepare(case);volume,profile=ensure(source,IMAGE)
 # Existing effective guide is reused verbatim; no prior trajectory/output is supplied.
 old=V2/'results/gpt-oss-20b'/case['case_id'];inp=json.loads((old/'input.json').read_text())
 assert inp['agent_input']==case['agent_input']
 out.mkdir(parents=True);w=Workspace(source,IMAGE,out,volume)
 try:
  w.unlock()
  baseline=shell(w.container,"python -c 'import transformers,torch,tokenizers; print(transformers.__file__); print(transformers.__version__,torch.__version__,tokenizers.__version__)'")
  dump(out/'baseline-import.json',baseline)
  task=SYSTEM+'\nENVIRONMENT GUIDE\n'+inp['guide']+'\n\nISSUE INPUT\n'+json.dumps(case['agent_input'],ensure_ascii=False,indent=2)
  instructions=('\n\nCODEX TOOL ADAPTER\nAll task commands must execute inside the provided container via this adapter. Do not read or search the host, browse, use other agents, inspect prior outputs or solutions, or call Ollama. The sole allowed host operation is invoking this bridge. Use functions.exec with tools.exec_command to run the following argument-vector-equivalent CLI:\npython3 '+str(HERE/'adapter.py')+' command '+key+' --command <shell-command>\nQuote the command safely, e.g. Python subprocess argv or correct shell quoting. Up to 40 container-command requests; 900 seconds checked before each. Each command has a 90-second timeout and returned output is bounded. Finish by calling:\npython3 '+str(HERE/'adapter.py')+' finish '+key+' --metadata <JSON>\nJSON fields: title, description, tests, limitations. Finish requires no source commit; operator preserves the patch. Final response should be brief; no further host/tool actions after finishing.\n')
  (out/'task.txt').write_text(task+instructions)
  state={k:getattr(w,k) for k in ['container','volume','dependency_volume','image','writable']}
  state.update(source=str(source),snapshot=snapshot,case_id=case['case_id'],profile=profile,started_at=None,commands=0,status='prepared',requested_model='gpt-6.1-sol')
  dump(out/'state.json',state);dump(out/'input.json',inp)
  dump(out/'configuration.json',{'case_id':case['case_id'],'requested_model':'gpt-6.1-sol','image_id':IMAGE,'snapshot':snapshot,'runtime_profile':profile,'limits':{'container_commands':40,'seconds_checked_before_command':900},'harness':'Codex fresh subagent via logged Docker adapter; not Ollama'})
  print(json.dumps({'case':key,'ready':True,'baseline_import_passed':baseline['returncode']==0}))
 except BaseException:w.close();raise

def command(key,cmd):
 out=folder(key)
 with (out/'adapter.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);state=json.loads((out/'state.json').read_text())
  if state['status'] not in ['prepared','working']:raise ValueError('Case not active')
  if state['started_at'] is None:state['started_at']=time.time()
  if state['commands']>=40 or time.time()-state['started_at']>=900:
   state['status']='limits_exceeded';dump(out/'state.json',state);print(json.dumps({'error':'Budget exhausted. Submit partial/unable metadata; do not issue more commands.'}));return
  state['commands']+=1;state['status']='working';dump(out/'state.json',state)
  result=shell(state['container'],cmd)
  with (out/'tool-events.jsonl').open('a') as f:f.write(json.dumps({'number':state['commands'],'command':cmd,'result':result,'at':time.time()})+'\n')
  print(json.dumps({'command_number':state['commands'],'remaining':40-state['commands'],**result}))

def finish(key,metadata):
 out=folder(key);state=json.loads((out/'state.json').read_text())
 if state['status'] not in ['prepared','working','limits_exceeded']:raise ValueError('Already finished')
 data=json.loads(metadata)
 if not all(isinstance(data.get(k),str) for k in ['title','description']):raise ValueError('Title and description required')
 dump(out/'finish.json',data)
 if state['status']!='limits_exceeded':state['status']='submitted'
 state['ended_at']=time.time();dump(out/'state.json',state);print('Candidate recorded. Stop here.')

def finalize(key):
 out=folder(key);state=json.loads((out/'state.json').read_text());w=workspace(state,out);source=Path(state['source'])
 try:
  base=state['snapshot']['starting_commit']
  diffcheck=shell(w.container,'git add --all && git diff --cached --check '+base)
  dump(out/'diff-check.json',diffcheck)
  patch=subprocess.check_output(['docker','exec',w.container,'git','diff','--cached','--binary',base]);(out/'implementation.patch').write_bytes(patch)
  names=[v for v in subprocess.check_output(['docker','exec',w.container,'git','diff','--cached','--name-only','-z',base]).decode().split('\0') if v]
  py=[n for n in names if n.endswith('.py')]
  syntax=shell(w.container,'python - '+shlex.join(py)+" <<'PY'\nimport ast,pathlib,sys\nfor name in sys.argv[1:]:\n p=pathlib.Path(name)\n if p.exists():ast.parse(p.read_text(),filename=name)\nprint('Parsed changed Python files')\nPY") if py else {'returncode':0,'output':'No Python changes'}
  dump(out/'syntax-check.json',syntax)
  if patch:
   commit=shell(w.container,'git -c user.name="CS588 Local Agent" -c user.email=agent@local.invalid commit -m "Frontier pilot proposal" && git bundle create /tmp/proposal.bundle --all')
   dump(out/'proposal-commit.json',commit)
   if commit['returncode']==0:subprocess.run(['docker','cp',w.container+':/tmp/proposal.bundle',str(out/'proposal.bundle')],check=True,capture_output=True)
  regression=verify(w,source,IMAGE,state['dependency_volume'],out,names,patch) if patch else {'status':'empty_patch'}
  dump(out/'independent-regression.json',regression)
  dump(out/'summary.json',{'case_id':state['case_id'],'requested_model':state['requested_model'],'status':state['status'],'container_commands':state['commands'],'nonempty_patch':bool(patch),'changed_files':names,'syntax_passed':syntax['returncode']==0,'diff_check_passed':diffcheck['returncode']==0,'independent_regression':regression,'formal_alignment_label':None})
  print((out/'summary.json').read_text())
 finally:
  w.close();state['container']=None;state['volume']=None;state['cleaned_up_at']=time.time();dump(out/'state.json',state)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['start','command','finish','finalize']);p.add_argument('case',choices=list(CASES));p.add_argument('--command');p.add_argument('--metadata');a=p.parse_args()
 if a.action=='start':start(a.case)
 elif a.action=='command':command(a.case,a.command)
 elif a.action=='finish':finish(a.case,a.metadata)
 else:finalize(a.case)
