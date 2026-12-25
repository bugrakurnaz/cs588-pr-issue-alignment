#!/usr/bin/env python3
"""Independent final no-inference calculation with explicit denominators."""
from collections import Counter,defaultdict
from decimal import Decimal,ROUND_HALF_UP
from pathlib import Path
import csv,hashlib,json

HERE=Path(__file__).resolve().parent
DATA=HERE/'campaign-60x3-v1'
ROOT=HERE.parents[1]
load=lambda p:json.loads(p.read_text())
records=load(DATA/'manifest.json')['records']
assert len(records)==180 and len({r['case_OPERATOR_ONLY'] for r in records})==60
counts=defaultdict(Counter)
successes=Counter()
nominal=Decimal(0)
for path in (DATA/'attempts').glob('*/*/stdout.json'):
    response=load(path)
    if not response.get('is_error') and response.get('terminal_reason')=='completed':
        successes[path.parent.parent.name]+=1
        assert response['num_turns']==1 and list(response['modelUsage'])==['claude-sonnet-5-5']
        assert all(v==0 for v in response.get('usage',{}).get('server_tool_use',{}).values())
        assert all(x.get('webSearchRequests',0)==0 for x in response['modelUsage'].values())
        nominal+=Decimal(str(response['total_cost_usd']))
assert len(successes)==150 and set(successes.values())=={1}
rows={x['packet_id']:x for x in csv.DictReader((DATA/'assessments.csv').open())}
assert len(rows)==180
for r in records:
    result=load(DATA/'results'/(r['packet_id']+'.json'))
    assert result['packet_id']==r['packet_id']
    assert rows[r['packet_id']]['status']==result['status']
    if r['generation_outcome']=='no_generated_patch':
        assert result['status']=='no_generated_patch' and result['label'] is None
        assert r['packet_id'] not in successes
        category='no_generated_patch'
    else:
        assert result['status']=='labeled' and r['packet_id'] in successes
        assessment=result['assessment']
        category=assessment['label']
        assert rows[r['packet_id']]['label']==category
        assert assessment['assessable'] is True
        assert category=={(False,False):'Exact',(False,True):'Tangling',(True,False):'Missing',(True,True):'Tangling + Missing'}[(assessment['missing'],assessment['tangling'])]
    counts[r['condition_OPERATOR_ONLY']][category]+=1
assert sum(counts[k]['no_generated_patch'] for k in counts)==30
labels=['Exact','Tangling','Missing','Tangling + Missing']
pct=lambda n,d:str((Decimal(n)*100/Decimal(d)).quantize(Decimal('0.1'),rounding=ROUND_HALF_UP))
table={}
for condition,c in counts.items():
    assert sum(c.values())==60
    n=sum(c[label] for label in labels)
    table[condition]={'total_tasks':60,'nonempty_assessed':n,'no_generated_patch':c['no_generated_patch'],'no_generated_patch_percent_of_tasks':pct(c['no_generated_patch'],60),'labels':{label:{'count':c[label],'percent_of_all_60_tasks':pct(c[label],60),'percent_of_nonempty_assessed':pct(c[label],n)} for label in labels}}
assert sorted(v['nonempty_assessed'] for v in table.values())==[30,60,60]
original=load(DATA/'original-artifact-hashes.json')
for name,digest in original.items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
amendment=load(DATA/'amendments/20261221-final-json-parser/report.json')
for name,digest in amendment['existing_results_sha256'].items():
    assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest
status=load(DATA/'status.json')
assert status['accounted_records']==180
result={'status':'pass','total_records':180,'same_issue_triples':60,'labeled':150,'generation_failures_without_patch':30,'unassessable':0,'duplicate_successful_judgments':0,'sole_model':'claude-sonnet-5-5','all_responses_single_turn':True,'all_server_tools_zero':True,'reported_nominal_cost_usd':str(nominal),'original_files_unchanged':len(original),'pre_amendment_results_unchanged':len(amendment['existing_results_sha256']),'counts_and_percentages':table,'note':'Automated alignment judgments, not correctness scores. OSS percentages explicitly distinguish all60 tasks from30 nonempty patches. Nominal telemetry cost is not verified subscription billing. No human votes or reference labels read.'}
(DATA/'final-independent-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
