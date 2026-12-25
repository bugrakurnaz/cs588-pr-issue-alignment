"""Standalone account-authenticated CLI launch with per-invocation context controls."""
import json,os,subprocess,tempfile,time,sys,hashlib,signal,tomllib
from pathlib import Path
HERE=Path(__file__).resolve().parent;OUT=HERE/'result'
CLI=os.environ.get('CODEX_APP_RUNTIME_CLI_PATH','/opt/homebrew/bin/codex')
DISABLE=['memories','shell_tool','unified_exec','view_image','apps','plugins','hooks','multi_agent','multi_agent_v2','browser_use','browser_use_external','browser_use_full_cdp_access','computer_use','in_app_browser','code_mode','tool_suggest','shell_snapshot','shell_snapshot_v2']
def environment():
 # Preserve ordinary home/auth lookup. Do not copy desktop context, API-key or tool-pipe variables.
 names=['HOME','PATH','LANG','LC_ALL','LC_CTYPE','TMPDIR','USER','LOGNAME','SHELL','TERM','SSL_CERT_FILE','SSL_CERT_DIR','HTTPS_PROXY','HTTP_PROXY','NO_PROXY']
 env={k:os.environ[k] for k in names if k in os.environ}
 env['PATH']='/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin:'+env.get('PATH','/usr/bin:/bin')
 return env
def options(cwd):
 values={'model':'gpt-6.1-sol','model_reasoning_effort':'low','project_doc_max_bytes':0,'memories.use_memories':False,'memories.generate_memories':False,'skills.include_instructions':False,'skills.bundled.enabled':False,'developer_instructions':'','model_instructions_file':str(OUT/'system.txt'),'web_search':'disabled','mcp_servers.experiment.command':sys.executable,'mcp_servers.experiment.args':[str(HERE/'mcp_server.py')],'mcp_servers.experiment.enabled_tools':['bash','finish'],'mcp_servers.experiment.required':True,'mcp_servers.experiment.tool_timeout_sec':110,'mcp_servers.experiment.default_tools_approval_mode':'approve','mcp_servers.experiment.tools.bash.approval_mode':'approve','mcp_servers.experiment.tools.finish.approval_mode':'approve','approval_policy':'never'}
 transport=tomllib.loads((Path.home()/'.codex/config.toml').read_text())
 for key in ['openai_base_url','model_catalog_json']:
  if key in transport:values[key]=transport[key]
 args=[]
 for f in DISABLE:args+=['--disable',f]
 args+=['--enable','skip_host_skill_discovery','--enable','code_mode_host']
 for k,v in values.items():args+=['-c',k+'='+json.dumps(v,separators=(',',':'))]
 return args,values

def preflight(cwd):
 args,values=options(cwd)
 prompt=(OUT/'issue.json').read_text()
 r=subprocess.run([CLI,*args,'-c','mcp_servers.node_repl.enabled=false','debug','prompt-input',prompt],cwd=cwd,env=environment(),capture_output=True,text=True,timeout=45)
 if r.returncode:raise RuntimeError('Context preflight failed: '+r.stderr[-2000:])
 messages=json.loads(r.stdout);text=r.stdout
 markers=['MEMORY_SUMMARY','memory_summary.md','0/3 complete fixes','frontier-pilot-20261127','PROMPT_REVIEW.md','Group_6__','12953','regression_gpt']
 found=[s for s in markers if s in text]
 report={'no_model_inference':True,'exit_code':r.returncode,'cwd_outside_project':str(cwd),'memory_markers_found':found,'context_sha256':hashlib.sha256(text.encode()).hexdigest(),'messages':[{'role':m.get('role'),'characters':sum(len(v.get('text','')) for v in m.get('content',[])),'text_sha256':hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest()} for m in messages]}
 (OUT/'context-preflight.json').write_text(json.dumps(report,indent=2)+'\n')
 if found:raise RuntimeError('Project context contamination in preflight')
 # No-inference MCP handshake, catalog and unexpected-tool rejection.
 reqs=[{'jsonrpc':'2.0','id':1,'method':'initialize','params':{'protocolVersion':'2024-11-05','capabilities':{},'clientInfo':{'name':'operator-smoke','version':'1'}}},{'jsonrpc':'2.0','id':2,'method':'tools/list'},{'jsonrpc':'2.0','id':3,'method':'tools/call','params':{'name':'host_shell','arguments':{}}}]
 smoke=subprocess.run([sys.executable,str(HERE/'mcp_server.py')],input='\n'.join(json.dumps(x) for x in reqs)+'\n',text=True,capture_output=True,env=environment(),timeout=15)
 replies=[json.loads(s) for s in smoke.stdout.splitlines()];assert [t['name'] for t in replies[1]['result']['tools']]==['bash','finish'];assert replies[2]['result']['isError']
 (OUT/'mcp-preflight.json').write_text(json.dumps({'no_model_inference':True,'replies':replies},indent=2)+'\n')
 return args,values

def main(mode):
 if mode=='preflight':
  with tempfile.TemporaryDirectory(prefix='cs588-context-check-') as cwd:
   _,values=preflight(cwd)
  (OUT/'effective-controls.json').write_text(json.dumps({'disabled_features':DISABLE,'config_overrides':values,'environment_variable_names':list(environment()),'user_config_modified':False},indent=2)+'\n')
  print('Preflight passed without inference.');return
 resume_id=None
 if mode=='resume':
  if (OUT/'resumption.json').exists() and json.loads((OUT/'state.json').read_text())['commands']!=0:raise FileExistsError('Do not retry a generation after task commands have begun')
  old=json.loads((OUT/'invocation.json').read_text());state=json.loads((OUT/'state.json').read_text());assert old.get('thread_id') and state['commands']==0
  resume_id=old['thread_id'];archive=OUT/('infrastructure-pause-'+str(len(list(OUT.glob('infrastructure-pause-*')))+1));archive.mkdir()
  for name in ['invocation.json','cli-stderr.log','cli-events.jsonl','resumption.json']:
   if (OUT/name).exists():(OUT/name).rename(archive/name)
  (OUT/'resumption.json').write_text(json.dumps({'same_thread_id':resume_id,'reason':'Restore the necessary Code Mode bridge, without enabling native host shell or project memory','case_commands_before_resumption':0},indent=2)+'\n')
 elif (OUT/'invocation.json').exists():raise FileExistsError('This one-case attempt has already been launched')
 with tempfile.TemporaryDirectory(prefix='cs588-clean-agent-') as cwd:
  args,values=preflight(cwd)
  command=[CLI,'exec','--ignore-user-config','--ignore-rules','--skip-git-repo-check','--sandbox','read-only','--json',*args]+(['resume',resume_id,'-'] if resume_id else ['-'])
  record={'argv':command,'cwd':cwd,'config_overrides':values,'disabled_features':DISABLE,'environment_variable_names':list(environment()),'started_at':time.time(),'inference_attempts_authorized':1}
  (OUT/'invocation.json').write_text(json.dumps(record,indent=2)+'\n')
  err=open(OUT/'cli-stderr.log','w');log=open(OUT/'cli-events.jsonl','w')
  p=subprocess.Popen(command,cwd=cwd,env=environment(),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,start_new_session=True)
  task=(OUT/'resumption-instruction.txt').read_text() if resume_id else (OUT/'issue.json').read_text()
  p.stdin.write(task);p.stdin.close()
  deadline=time.monotonic()+1100
  import selectors
  sel=selectors.DefaultSelector();sel.register(p.stdout,selectors.EVENT_READ)
  try:
   while p.poll() is None:
    if time.monotonic()>deadline:
     os.killpg(p.pid,signal.SIGTERM);record['controller_deadline_reached']=True;break
    for key,_ in sel.select(timeout=1):
     line=key.fileobj.readline()
     if not line:continue
     try:event=json.loads(line)
     except:continue
     # Do not export internal reasoning into the project artifact.
     if event.get('item',{}).get('type')=='reasoning':continue
     log.write(json.dumps(event)+'\n');log.flush()
     if event.get('type')=='thread.started':record['thread_id']=event.get('thread_id');print('Thread started:',event.get('thread_id'),flush=True)
     if event.get('type') in ['item.completed','error','turn.failed']:
      item=event.get('item',{});print(json.dumps({'event':event.get('type'),'item_type':item.get('type'),'tool':item.get('tool'),'message':event.get('message')})[:600],flush=True)
   for line in p.stdout:
    try:event=json.loads(line)
    except:continue
    if event.get('item',{}).get('type')!='reasoning':log.write(json.dumps(event)+'\n')
   try:p.wait(timeout=10)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
   record.update(exit_code=p.returncode,ended_at=time.time())
  finally:
   if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
   log.close();err.close();(OUT/'invocation.json').write_text(json.dumps(record,indent=2)+'\n')
  print(json.dumps({'exit_code':record.get('exit_code'),'thread_id':record.get('thread_id')}),flush=True)
if __name__=='__main__':main(sys.argv[1])
