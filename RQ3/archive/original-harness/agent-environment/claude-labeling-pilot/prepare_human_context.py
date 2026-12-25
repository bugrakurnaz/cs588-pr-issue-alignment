#!/usr/bin/env python3
"""Recover authentic before-files for net human diffs that differ from AI base."""
import hashlib,json,pathlib,re,urllib.request,time
import campaign

def get(url):
    req=urllib.request.Request(url,headers={'User-Agent':'CS588-reproducible-labeling'})
    with urllib.request.urlopen(req,timeout=60) as r:return r.read()

def main():
    errors=campaign.load(campaign.DATA/'preparation-errors.json')
    for e in errors:
        if e['condition']!='human':continue
        case=e['case']; pr=re.search(r'-pr-(\d+)-',case)[1]
        meta=campaign.load(campaign.ROOT/'agent-environment/campaign-v2/reference/pulls'/f'{pr}.json')
        folder=campaign.DATA/'human-context'/pr;folder.mkdir(parents=True,exist_ok=True)
        cache=folder/'compare.json'
        url=f"https://api.github.com/repos/huggingface/transformers/compare/{meta['baseSha']}...{meta['headSha']}"
        if not cache.exists():cache.write_bytes(get(url));time.sleep(1)
        merge=campaign.load(cache)['merge_base_commit']['sha']
        raw=(campaign.DATA/'human-diffs'/f'{pr}.diff').read_text()
        contexts={};checks=[]
        for block in re.split(r'(?=^diff --git )',raw,flags=re.M):
            name=re.search(r'^--- a/(.+)$',block,re.M)
            if not name:continue
            name=name[1]; target=folder/'files'/name
            assert target.resolve().is_relative_to((folder/'files').resolve())
            target.parent.mkdir(parents=True,exist_ok=True)
            source=f'https://raw.githubusercontent.com/huggingface/transformers/{merge}/{name}'
            if not target.exists():target.write_bytes(get(source));time.sleep(.2)
            data=target.read_bytes()
            oid=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
            expected=re.search(r'^index ([a-f0-9]+)\.\.',block,re.M)
            assert expected and oid.startswith(expected[1]), f'Before-file blob mismatch {pr} {name}'
            contexts[name]=data.decode()
            checks.append({'path':name,'url':source,'git_blob_sha1':oid,'diff_old_blob_prefix':expected[1],'sha256':hashlib.sha256(data).hexdigest()})
        campaign.save(folder/'manifest.json',{'pr':pr,'case':case,'actual_diff_base':merge,'ai_generation_base':meta['base_commit'],'compare_url':url,'files':checks,'note':'Authentic human net diff context; no patch changed or fuzzy application allowed'})
        print(pr,'verified context',len(contexts),flush=True)

if __name__=='__main__':main()
