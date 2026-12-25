"""Docker-internal source volume: read-only inspection, then writable implementation."""
import io
import json
from pathlib import Path
import subprocess
import tarfile
import uuid


class Workspace:
    def __init__(self,source,image,output,dependency_volume=None):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.image=image;self.volume='cs588-v2-'+uuid.uuid4().hex[:16]
        self.dependency_volume=dependency_volume;self.container=None;self.writable=False
        subprocess.run(['docker','volume','create',self.volume],check=True,capture_output=True)
        try:
            self.start(True)
            buffer=io.BytesIO()
            def owner(member):
                member.uid=member.gid=1000;member.uname=member.gname='agent';return member
            with tarfile.open(fileobj=buffer,mode='w') as archive:archive.add(source,arcname='.',filter=owner)
            subprocess.run(['docker','cp','-a','-',f'{self.container}:/workspace'],input=buffer.getvalue(),check=True,capture_output=True)
            self.stop();self.start(False)
            def git(*args):return subprocess.check_output(['docker','exec',self.container,'git',*args],text=True).strip()
            source_state={'commit':git('rev-parse','HEAD'),'commit_count':int(git('rev-list','--all','--count')),
                          'remotes':git('remote'),'working_tree_status':git('status','--porcelain')}
            expected=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
            assert source_state['commit']==expected and source_state['commit_count']==1
            assert not source_state['remotes'] and not source_state['working_tree_status']
            (self.output/'source-isolation.json').write_text(json.dumps(source_state,indent=2)+'\n')
        except BaseException:
            self.close();raise

    def start(self,writable):
        mount=f'type=volume,source={self.volume},target=/workspace'+('' if writable else ',readonly')
        args=['docker','run','-d','--rm','--name','cs588-v2-run-'+uuid.uuid4().hex[:10],
              '--platform','linux/amd64','--network','none','--cap-drop','ALL','--security-opt','no-new-privileges',
              '--memory','2g','--cpus','2','--pids-limit','256','--mount',mount,'-w','/workspace']
        for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
            args+=['-e',name+'=2']
        if self.dependency_volume:
            args+=['--mount',f'type=volume,source={self.dependency_volume},target=/opt/case-deps,readonly']
        args+=['-e','PYTHONPATH=/workspace/src:/workspace'+(':/opt/case-deps' if self.dependency_volume else '')]
        args+=[self.image,'sleep','2h']
        self.container=subprocess.check_output(args,text=True).strip();self.writable=writable
        state=json.loads(subprocess.check_output(['docker','inspect',self.container]))[0]
        assert state['HostConfig']['NetworkMode']=='none'
        assert all(m['Type']=='volume' for m in state['Mounts'])
        assert state['Config']['User'] in {'agent','1000','1000:1000'}
        source=next(m for m in state['Mounts'] if m['Destination']=='/workspace')
        assert source['RW']==writable
        with (self.output/'isolation.jsonl').open('a') as stream:
            stream.write(json.dumps({'writable_source':writable,'network':'none','mounts':state['Mounts'],'user':state['Config']['User'],'caps':state['HostConfig']['CapDrop']})+'\n')

    def unlock(self):
        if not self.writable:self.stop();self.start(True)

    def stop(self):
        if self.container:subprocess.run(['docker','rm','-f',self.container],capture_output=True);self.container=None

    def close(self):
        self.stop()
        if getattr(self,'volume',None):subprocess.run(['docker','volume','rm',self.volume],capture_output=True);self.volume=None
