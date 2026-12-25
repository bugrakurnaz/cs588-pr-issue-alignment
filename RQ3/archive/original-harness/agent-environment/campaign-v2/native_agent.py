"""Native Ollama tool loop. All shell actions run in an isolated task container."""
from datetime import datetime,timezone
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import posixpath
import shlex
import subprocess
import time
import urllib.error
import urllib.request

TOOLS=[
 {'type':'function','function':{'name':'bash','description':'Run one command in the isolated task workspace and receive its real output.',
  'parameters':{'type':'object','properties':{'cmd':{'type':'array','items':{'type':'string'}},'workdir':{'type':'string'}},'required':['cmd']}}},
 {'type':'function','function':{'name':'finish','description':'Submit the current candidate and truthful PR metadata, including partial or unable outcomes.',
  'parameters':{'type':'object','properties':{'title':{'type':'string'},'description':{'type':'string'},'tests':{'type':'string'},'limitations':{'type':'string'}},'required':['title','description']}}}
]

SYSTEM='''Implement a pull request that resolves the supplied issue in this historical repository.
Use bash to operate on the files and receive actual command output. Files persist between commands;
each command starts a new shell in /workspace unless workdir is supplied.
The environment guide below describes the available tools and dependencies.
Network access is disabled. Do not install packages, download weights, or introduce dependency stubs.
Do not weaken assertions, skip tests, or change test configuration to conceal failures.
Keep file searches within /workspace. Do not commit, push, publish, or contact anyone.
Use finish to submit the PR title, description, checks actually run, and limitations.
Failed or partial attempts are acceptable; report their outcome honestly.
'''


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');temporary.replace(path)


def api(payload,timeout=180):
    request=urllib.request.Request('http://127.0.0.1:11434/api/chat',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=timeout) as reply:return json.load(reply)


def unload(model):
    request=urllib.request.Request('http://127.0.0.1:11434/api/generate',data=json.dumps({'model':model,'keep_alive':0,'stream':False}).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request,timeout=30) as reply:reply.read()
    except Exception:pass


def shell(container,command,cwd='/workspace',timeout=90):
    cwd=posixpath.normpath(cwd)
    if not (cwd=='/workspace' or cwd.startswith('/workspace/') or cwd=='/tmp' or cwd.startswith('/tmp/')):
        return {'returncode':2,'output':'Working directory must be within /workspace or /tmp.'}
    try:
        result=subprocess.run(['docker','exec','-w',cwd,container,'timeout','--kill-after=3',str(timeout),'bash','-lc',command],
                              text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout+10,errors='replace')
        output=result.stdout
        if len(output)>12000:output=output[:6000]+'\n[output truncated; narrow the command]\n'+output[-6000:]
        return {'returncode':result.returncode,'output':output}
    except subprocess.TimeoutExpired as error:
        return {'returncode':124,'output':'Command exceeded the execution limit. Use a focused workspace command.', 'exception':str(error)}


def run(workspace,model,task,guide,output,context=131072,seed=211,limit=40,seconds=900):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    messages=[{'role':'system','content':SYSTEM+'\nENVIRONMENT GUIDE\n'+guide},{'role':'user','content':task}]
    log={'started_at':datetime.now(timezone.utc).isoformat(),'model':model,'context':context,'seed':seed,
         'system_sha256':hashlib.sha256(SYSTEM.encode()).hexdigest(),'tools':TOOLS,'messages':messages,'calls':[],'events':[]}
    start=time.monotonic();errors=0;finish=None;status='limits_exceeded'
    try:
        for number in range(1,limit+1):
            if time.monotonic()-start>seconds:break
            # Preserve issue/system content. Compact only older tool observations/thinking if necessary.
            if len(json.dumps(messages))>context*3:
                for item in messages[2:-6]:
                    item.pop('thinking',None)
                    if item.get('role')=='tool' and len(item.get('content',''))>500:
                        item['content']=item['content'][:250]+'\n[older observation compacted; re-read if needed]\n'+item['content'][-250:]
                log['events'].append({'call':number,'event':'old_observation_compaction'})
            payload={'model':model,'messages':messages,'tools':TOOLS,'stream':False,'keep_alive':'5m',
                     'options':{'num_ctx':context,'num_predict':8192,'temperature':0.2,'seed':seed}}
            if model.startswith('gpt-oss'):payload['think']='medium'
            record={'call':number,'request_sha256':hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),'request':deepcopy(payload)}
            print(f'{model} call {number}/{limit} phase={"work" if workspace.writable else "inspect"}',flush=True)
            try:
                reply=api(payload)
                record['response']=reply
            except Exception as error:
                record['error']=f'{type(error).__name__}: {error}';log['calls'].append(record)
                errors+=1;messages.append({'role':'user','content':'The request or tool-call format was rejected. Use one provided tool with valid JSON arguments; do not simulate results.'})
                dump(output/'transcript.json',log)
                if errors>=3:status='protocol_failure';break
                continue
            log['calls'].append(record);message=reply['message'];messages.append(deepcopy(message))
            calls=message.get('tool_calls') or []
            if not calls:
                errors+=1;messages.append({'role':'user','content':'Use a provided tool. Use finish with title, description, tests, limitations and completion when done.'})
                if errors>=3:status='protocol_failure';break
                dump(output/'transcript.json',log);continue
            errors=0
            for call in calls:
                function=call['function'];name=function['name'];args=function.get('arguments',{})
                if isinstance(args,str):
                    try:args=json.loads(args)
                    except json.JSONDecodeError:args={}
                if not isinstance(args,dict):args={}
                result={'error':'Unknown or invalid tool call. Use bash or finish.'}
                if name in {'bash','container.exec','functions.bash'}:
                    cmd=args.get('cmd',args.get('command'))
                    if isinstance(cmd,list) and cmd and all(isinstance(x,str) for x in cmd):
                        command=cmd[2] if len(cmd)==3 and cmd[:2] in (['bash','-lc'],['bash','-c'],['sh','-c']) else shlex.join(cmd)
                    else:command=cmd if isinstance(cmd,str) else None
                    if command:
                        print('  '+command[:180].replace('\n',' '),flush=True)
                        result=shell(workspace.container,command,args.get('workdir') or '/workspace')
                elif name=='finish':
                    valid=all(isinstance(args.get(k),str) and args[k].strip() for k in ['title','description'])
                    if not valid:
                        result={'error':'finish requires nonempty title and description strings. Include actual checks and limitations if available.'}
                    else:
                        finish=args;status='submitted';result={'status':'candidate recorded'}
                        dump(output/'pr-description.json',args)
                        (output/'PR_DESCRIPTION.md').write_text('# '+args['title']+'\n\n'+args['description']+'\n\n## Tests\n\n'+json.dumps(args.get('tests','Not reported'),ensure_ascii=False)+'\n\n## Limitations\n\n'+json.dumps(args.get('limitations','Not reported'),ensure_ascii=False)+'\n')
                messages.append({'role':'tool','tool_name':name,'content':json.dumps(result,ensure_ascii=False)})
                log['events'].append({'call':number,'tool':name,'arguments':args,'result':result})
                if finish is not None:break
            dump(output/'transcript.json',log)
            if finish is not None:break
    finally:
        log['ended_at']=datetime.now(timezone.utc).isoformat();dump(output/'transcript.json',log)
        unload(model)
    result={'status':status,'model_calls':len(log['calls']),'elapsed_seconds':round(time.monotonic()-start,2),'planning_required':False,'finish':finish,
            'generated_tokens':sum(c.get('response',{}).get('eval_count',0) for c in log['calls']),
            'evaluated_prompt_tokens':sum(c.get('response',{}).get('prompt_eval_count',0) for c in log['calls']),
            'native_api_seconds':round(sum(c.get('response',{}).get('total_duration',0) for c in log['calls'])/1e9,3)}
    dump(output/'agent-result.json',result)
    return result
