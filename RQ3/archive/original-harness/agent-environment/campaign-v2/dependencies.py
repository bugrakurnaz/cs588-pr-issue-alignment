"""Choose a bounded tokenizer wheel compatible with the pinned source."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parent
VERSIONS=['0.5.2','0.6.0','0.7.0','0.8.1rc2','0.9.4','0.10.3','0.11.6','0.12.1','0.13.3','0.14.1','0.15.2','0.19.1']


def constraint(source,package='tokenizers'):
    for name in ['src/transformers/dependency_versions_table.py','setup.py']:
        path=source/name
        if not path.exists():continue
        tree=ast.parse(path.read_text())
        values=[n.value for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str)]
        matches=[v for v in values if re.fullmatch(re.escape(package)+r'[<>=!~0-9.,a-z\s]+',v)]
        if matches:return matches[0]
    raise ValueError('Cannot statically identify '+package+' constraint')


def compatibility_stack(source):
    """Release-family packages; source constraints take precedence over the date bucket."""
    minor=0
    for path in [source/'src/transformers/__init__.py',source/'transformers/__init__.py']:
        if path.exists():
            match=re.search(r'__version__\s*=\s*[\'"]4\.(\d+)',path.read_text())
            if match:minor=int(match[1]);break
    if minor<=26:
        return ['huggingface-hub==0.10.1','accelerate==0.15.0','datasets==2.6.1','fsspec==2022.11.0','responses==0.18.0','dill==0.3.5.1','multiprocess==0.70.13']
    if minor<=35:
        return ['huggingface-hub==0.17.3','accelerate==0.24.1','datasets==2.14.7','fsspec==2023.10.0','dill==0.3.7','multiprocess==0.70.15']
    return []


def ensure(source,image):
    """Persist the first environment decision so both model passes use the same one."""
    directory=HERE/'runtime-case-profiles';directory.mkdir(exist_ok=True)
    path=directory/(source.name+'-'+hashlib.sha256(image.encode()).hexdigest()[:12]+'.json')
    if path.exists():
        stored=json.loads(path.read_text());volume=stored['volume'];profile=stored['profile']
        if volume and subprocess.run(['docker','volume','inspect',volume],capture_output=True).returncode:
            rebuilt,new_profile=_ensure(source,image)
            if rebuilt!=volume or new_profile.get('packages')!=profile.get('packages'):
                raise RuntimeError('Cannot recreate the identical persisted environment; audit required')
        return volume,profile
    volume,profile=_ensure(source,image)
    temporary=path.with_suffix('.json.partial')
    temporary.write_text(json.dumps({'source_sha':source.name,'image_id':image,'volume':volume,'profile':profile},indent=2)+'\n');temporary.replace(path)
    return volume,profile


def _ensure(source,image):
    fallback={'image_id':image,'tokenizers':'0.8.1rc2 (base image)','overlay_available':False}
    undeclared=False
    try:requirement=constraint(source)
    except ValueError:
        requirement='tokenizers==0.8.1rc2';undeclared=True
    script='from packaging.requirements import Requirement; from packaging.version import Version; import sys; r=Requirement(sys.argv[1]); v=[v for v in sys.argv[2:] if Version(v) in r.specifier]; print(v[-1] if v else "NONE")'
    version=subprocess.check_output(['docker','run','--rm','--network','none',image,'python','-c',script,requirement,*VERSIONS],text=True).strip()
    if version=='NONE':return None,{**fallback,'required':requirement,'limitation':'No compatible wheel in the bounded prepared version set; runtime checks may be unavailable.'}
    stack=compatibility_stack(source)
    if stack:
        try:hub_requirement=constraint(source,'huggingface-hub')
        except ValueError:hub_requirement='huggingface-hub'
        script='from packaging.requirements import Requirement; from packaging.version import Version; import sys; assert Version(sys.argv[2]) in Requirement(sys.argv[1]).specifier'
        compatible=subprocess.run(['docker','run','--rm','--platform','linux/amd64','--network','none',image,'python','-c',script,hub_requirement,stack[0].split('==')[1]],capture_output=True).returncode==0
        if not compatible:stack=[]
    packages=['tokenizers=='+version]+stack
    if (source/'pytorch_pretrained_bert').is_dir() or (source/'pytorch_transformers').is_dir():
        packages+=['boto3==1.34.162','botocore==1.34.162','s3transfer==0.10.2','jmespath==1.0.1','urllib3==1.26.20']
    key=hashlib.sha256((image+'|'+','.join(packages)).encode()).hexdigest()[:16]
    volume='cs588-v2-deps-'+key
    path=HERE/'runtime-profiles'/(key+'.json')
    if path.exists() and subprocess.run(['docker','volume','inspect',volume],capture_output=True).returncode==0:
        return volume,json.loads(path.read_text())
    subprocess.run(['docker','volume','create',volume],check=True,capture_output=True)
    command=['docker','run','--rm','--platform','linux/amd64','--user','root','--memory','2g','--cpus','2',
             '--mount',f'type=volume,source={volume},target=/opt/case-deps',image,
             'python','-m','pip','install','--no-cache-dir','--only-binary=:all:','--no-deps','--target','/opt/case-deps',*packages]
    result=subprocess.run(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=300)
    if result.returncode:
        subprocess.run(['docker','volume','rm',volume],capture_output=True)
        return None,{**fallback,'required':requirement,'limitation':'Compatible binary wheel installation unavailable; runtime checks may be unavailable.','installation_log':result.stdout}
    record={'key':key,'image_id':image,'volume':volume,'tokenizers':version,'packages':packages,'tokenizer_constraint_undeclared':undeclared,'installation_log':result.stdout,
            'selection_policy':'Highest compatible pinned tokenizer candidate; release-family Hub, Accelerate and Datasets compatibility stack when its Hub satisfies source constraints; no Transformers distribution installed.'}
    path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(record,indent=2)+'\n')
    return volume,record
