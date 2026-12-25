"""Loopback Responses adapter: present the exact bash/finish schemas to the local backend.
No prompt rewriting, tool execution, teaching, or issue-specific logic. Decode
only deterministic tool-call envelopes; never change command arguments. The original Code Mode runtime still
validates and executes code; its only task tools remain Docker bash and finish.
"""
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import copy
import hashlib
import json
from pathlib import Path
import threading
import socketserver
import time
import uuid
import urllib.request
import urllib.error
HERE=Path(__file__).resolve().parent
GATE=threading.Lock()

VALIDATION_MESSAGE='Tool invocation rejected: arguments were not valid JSON. No command was executed. Use valid JSON arguments for the declared bash or finish tool.'
VALIDATION_SOURCE='// @exec: {"yield_time_ms": 10000, "max_output_tokens": 1000}\ntext('+json.dumps({'error':VALIDATION_MESSAGE,'command_executed':False},separators=(',',':'))+');'

def validation_response():
    ident=uuid.uuid4().hex
    return {'id':'resp_validation_'+ident,'object':'response','created_at':int(time.time()),'status':'completed','model':'gpt-oss:20b','output':[{'type':'custom_tool_call','id':'ctc_'+ident,'call_id':'call_'+ident,'name':'exec','input':VALIDATION_SOURCE,'status':'completed'}]}

def query_backend(post):
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(post,timeout=240) as reply:
            return json.load(reply),{}
    except urllib.error.HTTPError as error:
        raw=error.read().decode('utf-8','replace')
        try:body=json.loads(raw).get('error',{})
        except (ValueError,AttributeError):body={}
        message=body.get('message','') if isinstance(body,dict) else str(body)
        # Fail closed for every other service failure. Never salvage raw JSON.
        if error.code==500 and message.startswith('error parsing tool call:') and 'raw=' in message and 'err=' in message:
            return validation_response(),{'model_tool_format_error':True,'validation_feedback_only':True,'upstream_http_status':500,'upstream_error_body':str(body)[:2000],'usage_unavailable_for_rejected_generation':True}
        # Retain the body for the ordinary error handler, which will consume it.
        import io
        raise urllib.error.HTTPError(error.url,error.code,error.reason,error.headers,io.BytesIO(raw.encode())) from error

def schemas():
    import importlib.util
    path=HERE.parent/'frontier-clean-20261127/mcp_server.py'
    spec=importlib.util.spec_from_file_location('gateway_schema',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return [{'type':'function','name':t['name'],'description':t['description'],
             'parameters':t['inputSchema'],'strict':False} for t in module.SCHEMAS]


def adapt_request(original):
    import re
    d=copy.deepcopy(original)
    names=[t.get('name') for t in d.get('tools',[])]
    if set(names)-{'exec','wait'}:raise ValueError('Unexpected offered tools: '+str(names))
    assert d['model']=='gpt-oss:20b'
    assert d.get('reasoning',{}).get('effort')=='low'
    d['tools']=schemas()
    rebuilt=[];validation_calls=set()
    for item in d.get('input',[]):
        # This Ollama Responses path drops developer messages. Preserve their
        # exact text as system instructions in the same ordered position.
        if item.get('role')=='developer':item['role']='system'
        if item.get('type')=='custom_tool_call':
            source=item.pop('input')
            if source==VALIDATION_SOURCE:
                validation_calls.add(item['call_id'])
                continue
            match=re.fullmatch(r'// @exec: .*?\ntext\(await tools\.mcp__experiment__(bash|finish)\((.*)\)\);',source,re.S)
            assert match,'Unexpected Code Mode replay source'
            item['type']='function_call';item['name']=match[1];item['arguments']=match[2]
            json.loads(item['arguments'])
        elif item.get('type')=='custom_tool_call_output':
            if item['call_id'] in validation_calls:
                rebuilt.append({'type':'message','role':'user','content':[{'type':'input_text','text':'Tool validation observation: '+(item['output'] if isinstance(item['output'],str) else json.dumps(item['output'],ensure_ascii=False))}]})
                continue
            item['type']='function_call_output'
        rebuilt.append(item)
    d['input']=rebuilt
    d['stream']=False;d.pop('include',None)
    return d,{'bash','finish'}


def adapt_response(original,allowed):
    d=copy.deepcopy(original)
    d['output']=[x for x in d.get('output',[]) if x.get('type')!='reasoning']
    for item in d['output']:
        if item.get('type')=='function_call':
            assert item.get('name') in allowed,'Model returned a tool outside bash/finish'
            args=json.loads(item.pop('arguments'));assert isinstance(args,dict)
            source='// @exec: {"yield_time_ms": 100000, "max_output_tokens": 10000}\ntext(await tools.mcp__experiment__'+item['name']+'('+json.dumps(args,separators=(',',':'))+'));'
            item.update(type='custom_tool_call',name='exec',input=source)
    return d

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args):pass
    def send_json(self,status,data):
        b=json.dumps(data).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
    def do_GET(self):
        if self.path in ['/health','/v1/models']:
            self.send_json(200,{'object':'list','data':[{'id':'gpt-oss:20b','object':'model','owned_by':'local'}]});return
        self.send_json(404,{'error':{'message':'Endpoint disabled'}})
    def do_POST(self):
        if self.path!='/v1/responses':self.send_json(403,{'error':{'message':'Only local Responses inference is allowed'}});return
        if not GATE.acquire(blocking=False):self.send_json(429,{'error':{'message':'Concurrent inference is disabled'}});return
        record={'at':time.time(),'path':self.path}
        try:
            raw=self.rfile.read(int(self.headers['Content-Length']));request=json.loads(raw)
            record.update(model=request.get('model'),reasoning=request.get('reasoning'),request_sha256=hashlib.sha256(raw).hexdigest(),tools=[{'type':t['type'],'name':t.get('name')} for t in request.get('tools',[])])
            record['input_messages']=[{'type':x.get('type'),'role':x.get('role'),'chars':len(json.dumps(x.get('content',''))),'sha256':hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()} for x in request.get('input',[]) if x.get('role') in ['system','developer','user']]
            record['instructions_characters']=len(request.get('instructions',''))
            converted,custom=adapt_request(request)
            before_messages=[x for x in request.get('input',[]) if x.get('role') in ['system','developer','user']]
            after_messages=[x for x in converted.get('input',[]) if x.get('role') in ['system','developer','user']]
            expected=[x.get('content') for x in before_messages]
            actual=iter(x.get('content') for x in after_messages)
            assert all(any(v==wanted for v in actual) for wanted in expected)
            record['message_texts_preserved']=True
            record['role_mapping']='developer->system; ordered content unchanged'
            record['model_facing_tools']=[t['name'] for t in converted['tools']]
            post=urllib.request.Request('http://127.0.0.1:11435/v1/responses',data=json.dumps(converted).encode(),headers={'Content-Type':'application/json'})
            response,fault=query_backend(post)
            record.update(fault)
            if not fault.get('validation_feedback_only'):
                response=adapt_response(response,custom)
            record.update(success=True,output_types=[x['type'] for x in response.get('output',[])],usage=response.get('usage'))
            if not request.get('stream'):self.send_json(200,response);return
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Cache-Control','no-cache');self.send_header('Connection','close');self.end_headers();self.close_connection=True
            def emit(kind,**kw):
                event={'type':kind,**kw};self.wfile.write(('event: '+kind+'\ndata: '+json.dumps(event)+'\n\n').encode());self.wfile.flush()
            initial={**response,'status':'in_progress','output':[]}
            emit('response.created',response=initial)
            for index,item in enumerate(response.get('output',[])):
                emit('response.output_item.added',output_index=index,item=item)
                # The complete output_item.done contains the unchanged tool input.
                emit('response.output_item.done',output_index=index,item=item)
            emit('response.completed',response=response)
        except Exception as error:
            record.update(success=False,error=type(error).__name__+': '+str(error))
            if isinstance(error,urllib.error.HTTPError):
                body=error.read().decode('utf-8','replace')
                try:body=json.loads(body).get('error',body)
                except (ValueError,AttributeError):pass
                record['upstream_http_status']=error.code
                record['upstream_error_body']=str(body)[:2000]
            try:self.send_json(502,{'error':{'message':record['error'],'type':'local_transport_error'}})
            except (BrokenPipeError,ConnectionResetError):pass
        finally:
            record['ended_at']=time.time()
            with (HERE/'transport-requests.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            GATE.release()
class LoopbackServer(ThreadingHTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name='localhost'
        self.server_port=self.server_address[1]

if __name__=='__main__':LoopbackServer(('127.0.0.1',11436),Handler).serve_forever()
