"""Prepare an arbitrary pinned case without transferring upstream Git history."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import urllib.request
import urllib.error
import time
import fcntl

HERE=Path(__file__).resolve().parent
CACHE=HERE.parent/'cache/campaign-v2-snapshots'


def prepare(case):
    sha=case['base_commit']
    if not re.fullmatch('[a-f0-9]{40}',sha):raise ValueError('Invalid base SHA')
    CACHE.mkdir(parents=True,exist_ok=True)
    with (CACHE/(sha+'.lock')).open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _prepare(case)


def _prepare(case):
    sha=case['base_commit']
    if not re.fullmatch('[a-f0-9]{40}',sha):raise ValueError('Invalid base SHA')
    CACHE.mkdir(parents=True,exist_ok=True)
    archive=CACHE/(sha+'.tar.gz');source=CACHE/sha
    manifest=HERE/'snapshots'/(sha+'.json')
    if source.exists() and manifest.exists():
        record=json.loads(manifest.read_text())
        clean=subprocess.check_output(['git','-C',str(source),'status','--porcelain'],text=True)
        head=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
        history=subprocess.check_output(['git','-C',str(source),'rev-list','--all','--count'],text=True).strip()
        remotes=subprocess.check_output(['git','-C',str(source),'remote'],text=True).strip()
        ignored=subprocess.check_output(['git','-C',str(source),'ls-files','--others','--ignored','--exclude-standard'],text=True)
        if clean or ignored or remotes or history!='1' or head!=record['starting_commit']:raise ValueError('Cached baseline has been modified or contains additional history/files')
        return source,record
    if source.exists():raise ValueError('Incomplete snapshot requires inspection: '+str(source))
    url=f'https://codeload.github.com/huggingface/transformers/tar.gz/{sha}'
    if not archive.exists():
        temporary=archive.with_suffix('.partial')
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url,timeout=180) as response,temporary.open('wb') as stream:
                    total=0
                    while chunk:=response.read(1024*1024):
                        total+=len(chunk)
                        if total>300*1024*1024:raise ValueError('Archive exceeds download safety limit')
                        stream.write(chunk)
                break
            except urllib.error.HTTPError as error:
                if error.code in (404,410) or attempt==2:raise
                time.sleep(15)
            except (urllib.error.URLError,TimeoutError):
                if attempt==2:raise
                time.sleep(15)
        temporary.replace(archive)
    checksum=hashlib.sha256(archive.read_bytes()).hexdigest()
    source.mkdir()
    size=0;count=0
    with tarfile.open(archive) as bundle:
        for member in bundle:
            parts=Path(member.name).parts[1:]
            if not parts:continue
            if '..' in parts or '.git' in parts or member.islnk() or member.name.startswith('/'):
                raise ValueError('Unexpected archive path: '+member.name)
            target=source.joinpath(*parts)
            if not target.resolve().is_relative_to(source):raise ValueError('Path escapes source')
            if member.isdir():target.mkdir(parents=True,exist_ok=True)
            elif member.issym():
                if not (target.parent/member.linkname).resolve().is_relative_to(source):raise ValueError('Escaping symlink')
                target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(member.linkname)
            elif member.isfile():
                size+=member.size;count+=1
                if size>1024**3 or count>50000:raise ValueError('Extracted source exceeds safety limit')
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(bundle.extractfile(member).read());target.chmod(member.mode & 0o777)
            else:raise ValueError('Unexpected archive member type')
    env=dict(os.environ,GIT_AUTHOR_DATE='2000-01-01T00:00:00Z',GIT_COMMITTER_DATE='2000-01-01T00:00:00Z')
    def git(*args):return subprocess.check_output(['git','-C',str(source),*args],env=env,text=True).strip()
    git('init','-b','task')
    for key,value in [('user.name','CS588 Local Agent'),('user.email','agent@local.invalid'),('gc.auto','0'),('maintenance.auto','false')]:git('config',key,value)
    git('add','--force','.');git('commit','-m','Initial task snapshot');git('repack','-ad')
    if git('rev-list','--count','HEAD')!='1' or git('remote') or git('status','--porcelain'):raise ValueError('Invalid isolated baseline')
    record={'base_sha':sha,'archive_url':url,'archive_sha256':checksum,'starting_commit':git('rev-parse','HEAD'),
            'starting_tree':git('rev-parse','HEAD^{tree}'),'file_count':count,'uncompressed_bytes':size,
            'original_git_history_included':False,'remotes':[]}
    manifest.parent.mkdir(exist_ok=True);manifest.write_text(json.dumps(record,indent=2)+'\n')
    return source,record


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('case',type=Path);args=parser.parse_args()
    source,record=prepare(json.loads(args.case.read_text()));print(json.dumps({'source':str(source),**record},indent=2))
