"""Independent, offline checks; never imports package analysis or model code.

Run: python3 validation/independent_verify.py
Prints computed evidence; writes nothing. Expected/results are only comparison
targets, never sources for statistics, condition counts or label derivation.
"""
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
labels = ['Exact', 'Tangling', 'Missing', 'Tangling + Missing']
normalize = lambda x: 'Tangling + Missing' if x in ['Missing and Tangling', 'Missing + Tangling', 'Tangling and Missing'] else x


def main():
    with (DATA/'labels/paired-labels.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r['case_id'])
    assert len(rows) == len({r['case_id'] for r in rows}) == 60
    votes = read(DATA/'labels/initial-votes.json')['cases']
    decisions = {r['case_id']:r for r in read(DATA/'labels/adjudications.json')['decisions']}
    paired = {r['case_id']:r for r in rows}
    agreements = 0
    for r in votes:
        a,b = normalize(r['label_1']), normalize(r['label_2'])
        assert r['agreement'] == (a == b)
        if a == b:
            agreements += 1
            final = a
            assert r['case_id'] not in decisions
        else:
            d = decisions[r['case_id']]
            assert d['original_votes'] == {'REVIEWER '+r['reviewer_1']:r['label_1'], 'REVIEWER '+r['reviewer_2']:r['label_2']}
            final = normalize(d['final_label'])
        assert paired[r['case_id']]['generated_pr_final_label'] == final
    assert agreements == 47 and len(decisions) == 13
    distributions = {k:dict(Counter(r[k] for r in rows)) for k in ['human_pr_final_label','generated_pr_final_label']}
    endpoints = {}
    for name, positive in [('exact', {'Exact'}), ('any_tangling', {'Tangling','Tangling + Missing'})]:
        table = [[0,0],[0,0]]
        for r in rows:
            table[int(r['human_pr_final_label'] in positive)][int(r['generated_pr_final_label'] in positive)] += 1
        b,c = table[1][0], table[0][1]
        n = b+c
        p = min(Fraction(1),sum((Fraction(math.comb(n,k),2**n) for k in range(min(b,c)+1)), Fraction(0))*2) if n else Fraction(1)
        endpoints[name] = dict(table=table, difference_percentage_points=100*(c-b)/60,p=float(p),p_fraction=str(p))
    running = Fraction(0)
    for i,name in enumerate(sorted(endpoints,key=lambda x:endpoints[x]['p'])):
        running = max(running,min(Fraction(1),Fraction(endpoints[name]['p_fraction'])*(2-i)))
        endpoints[name]['holm_p'] = float(running)
    # Independent paired percentile implementation, reproducing the specified
    # shared index stream, seed and linear interpolation; no study imports.
    groups = [[i for i,r in enumerate(rows) if r['human_pr_final_label']==label] for label in labels]
    differences = {
        'exact':[int(r['generated_pr_final_label']=='Exact')-int(r['human_pr_final_label']=='Exact') for r in rows],
        'any_tangling':[int('Tangling' in r['generated_pr_final_label'])-int('Tangling' in r['human_pr_final_label']) for r in rows],
    }
    intervals = {}
    for stratified in [False,True]:
        rng = random.Random(20261220)
        samples = {k:[] for k in differences}
        for _ in range(10000):
            indices = [g[rng.randrange(len(g))] for g in groups for _ in g] if stratified else [rng.randrange(60) for _ in range(60)]
            for k,v in differences.items():
                samples[k].append(sum(v[i] for i in indices)/60)
        intervals[str(stratified)] = {}
        for k,v in samples.items():
            v.sort()
            ci=[]
            for q in [.025,.975]:
                at=9999*q; lo=math.floor(at); hi=math.ceil(at)
                ci.append(100*(v[lo]+(v[hi]-v[lo])*(at-lo)))
            intervals[str(stratified)][k]=ci
        reference = read(ROOT/'expected'/('stratified-paired.json' if stratified else 'primary-paired.json'))
        for r in reference['endpoints']:
            assert intervals[str(stratified)][r['endpoint']]==r['bootstrap_95_ci_percentage_points']
            if not stratified:
                e=endpoints[r['endpoint']]
                assert e['table']==r['paired_table_rows_human_0_1_cols_ai_0_1']
                assert e['p']==r['mcnemar_two_sided_p'] and e['holm_p']==r['mcnemar_holm_adjusted_p']
    mapping={r['case_id_OPERATOR_ONLY']:r['public_id'] for r in read(DATA/'cohort/case-map.json')}
    counts={k:Counter() for k in ['human','gpt-6.1-sol','gpt-oss-20b-original']}
    seen=set(); agreement=0
    for r in read(DATA/'judge/manifest.json')['records']:
        cid=mapping[r['case_OPERATOR_ONLY']]; condition=r['condition_OPERATOR_ONLY']; pid=r['packet_id']
        assert (cid,condition) not in seen
        seen.add((cid,condition))
        source=DATA/(f'human-prs/{cid}.diff' if condition=='human' else f'generation/{"sol" if condition=="gpt-6.1-sol" else "oss"}/{cid}/implementation.patch')
        assert sha(source)==r['source_sha256']
        result=read(DATA/f'judge/results/{pid}.json')
        if source.stat().st_size==0:
            assert condition=='gpt-oss-20b-original' and r['generation_outcome']==result['status']=='no_generated_patch'
            assert not (DATA/f'judge/packets/{pid}.json').exists()
            assert not (DATA/f'judge/responses/{pid}.json').exists()
            label='No generated patch'
        else:
            assert r['generation_outcome']=='nonempty_patch' and result['status']=='labeled'
            packet=DATA/f'judge/packets/{pid}.json'
            assert sha(packet)==r['packet_sha256']
            packet=read(packet)
            assert set(packet)=={'packet_id','issue','patch','historical_source'}
            assert packet['packet_id']==pid and packet['issue']==read(DATA/f'generation/sol/{cid}/issue.json')
            # Normalization may change diff headers/context, but it must retain
            # all ordered additions/deletions from every archived candidate.
            changes=lambda text:[line for line in text.splitlines() if line.startswith(('+','-')) and not line.startswith(('+++','---'))]
            assert changes(source.read_text())==changes(packet['patch'])
            a=result['assessment']
            assert a['assessable']
            label={(False,False):'Exact',(False,True):'Tangling',(True,False):'Missing',(True,True):'Tangling + Missing'}[a['missing'],a['tangling']]
            assert normalize(a['label'])==label
            if condition=='gpt-6.1-sol':
                agreement+=label==paired[cid]['generated_pr_final_label']
        counts[condition][label]+=1
    assert len(seen)==180 and all(sum(v.values())==60 for v in counts.values())
    generation={}
    for condition in ['sol','oss']:
        folders=sorted((DATA/'generation'/condition).iterdir())
        assert len(folders)==60 and {p.name for p in folders}==set(paired)
        generation[condition]={'nonempty':sum((p/'implementation.patch').stat().st_size>0 for p in folders),'interrupted':sum(read(p/'invocation.json')['exit_code']!=0 for p in folders)}
        for p in folders:
            assert read(p/'summary.json')['nonempty_patch']==bool((p/'implementation.patch').stat().st_size)
            assert read(p/'issue.json')==read(DATA/f'cohort/cases/{p.name}.json')['agent_input']
            cfg=read(p/'configuration.json')
            assert cfg['effort']=='low' and cfg['limits']=={'container_commands':40,'command_seconds':90,'task_seconds_checked_before_command':900,'controller_seconds':1100}
    manifest=read(ROOT/'provenance/export-manifest.json')
    for entry in manifest:
        p=ROOT/entry['export']
        assert sha(p)==entry['export_sha256'],entry['export']
        if entry['transformation']=='byte-identical':
            assert entry['source_sha256']==entry['export_sha256']
    print(json.dumps({'status':'PASS','primary_distributions':distributions,'paired_tests':endpoints,'bootstrap_CIs':intervals,'automated_counts':{k:dict(v) for k,v in counts.items()},'sol_automated_primary_agreement':agreement,'generation':generation,'provenance_entries_verified':len(manifest)},indent=2))


if __name__=='__main__':
    main()
