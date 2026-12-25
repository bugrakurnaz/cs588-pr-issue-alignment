"""Minimal stdio MCP gateway. Model tools cannot select a host command or case."""
import sys,json,time,shlex,fcntl
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'campaign-v2'))
from native_agent import shell,dump
OUT=HERE/'result'
SCHEMAS=[{'name':'bash','description':'Run one command in the isolated task workspace and receive its real output.','inputSchema':{'type':'object','properties':{'cmd':{'type':'array','items':{'type':'string'}},'workdir':{'type':'string'}},'required':['cmd'],'additionalProperties':False}}, {'name':'finish','description':'Submit the current candidate and truthful PR metadata, including partial or unable outcomes.','inputSchema':{'type':'object','properties':{k:{'type':'string'} for k in ['title','description','tests','limitations']},'required':['title','description'],'additionalProperties':False}}]
def call(name,args):
 with (OUT/'gateway.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);s=json.loads((OUT/'state.json').read_text())
  if s['status'] not in ['prepared','working','limits_exceeded']:raise ValueError('Case already finished')
  if name=='finish':
   if not all(isinstance(args.get(k),str) for k in ['title','description']):raise ValueError('Title and description required')
   dump(OUT/'finish.json',args)
   if s['status']!='limits_exceeded':s['status']='submitted'
   s['ended_at']=time.time();result={'status':'candidate recorded; stop tool use'}
  elif name=='bash':
   cmd=args.get('cmd');cwd=args.get('workdir','/workspace')
   if not isinstance(cmd,list) or not cmd or not all(isinstance(v,str) for v in cmd):raise ValueError('cmd must be a nonempty string array')
   if s['started_at'] is None:s['started_at']=time.time()
   if s['commands']>=40 or time.time()-s['started_at']>=900:
    s['status']='limits_exceeded';dump(OUT/'state.json',s);return {'error':'Budget reached; submit partial or unable metadata with finish.'}
   s['commands']+=1;s['status']='working';dump(OUT/'state.json',s)
   result=shell(s['container'],shlex.join(cmd),cwd=cwd,timeout=90)
  else:raise ValueError('Tool not allowed')
  dump(OUT/'state.json',s)
  with (OUT/'tool-events.jsonl').open('a') as f:f.write(json.dumps({'at':time.time(),'tool':name,'arguments':args,'result':result,'command_number':s['commands']})+'\n')
  return result

def handle(req):
 method=req.get('method');p=req.get('params',{})
 if method=='initialize':return {'protocolVersion':p.get('protocolVersion','2024-11-05'),'capabilities':{'tools':{}},'serverInfo':{'name':'isolated-experiment','version':'1'}}
 if method=='tools/list':return {'tools':SCHEMAS}
 if method=='tools/call':
  try:r=call(p['name'],p.get('arguments',{}));return {'content':[{'type':'text','text':json.dumps(r)}],'isError':bool(r.get('error'))}
  except Exception as e:return {'content':[{'type':'text','text':str(e)}],'isError':True}
 if method=='ping':return {}
 if method in ['resources/list','resources/templates/list','prompts/list']:return {'resources':[]} if method=='resources/list' else {'resourceTemplates':[]} if method=='resources/templates/list' else {'prompts':[]}
 raise ValueError('Method not allowed')

def main():
 for line in sys.stdin:
  try:
   req=json.loads(line)
   if 'id' not in req:continue
   try:reply={'jsonrpc':'2.0','id':req['id'],'result':handle(req)}
   except Exception as e:reply={'jsonrpc':'2.0','id':req['id'],'error':{'code':-32601,'message':str(e)}}
   print(json.dumps(reply),flush=True)
  except Exception as e:print('Gateway protocol error: '+str(e),file=sys.stderr,flush=True)
if __name__=='__main__':main()
