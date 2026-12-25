#!/usr/bin/env python3
"""Rebuild blinded Claude assessment tables only; never reads human votes."""
import collections,csv,io,json,pathlib
HERE=pathlib.Path(__file__).resolve().parent
DATA=HERE/'campaign-60x3-v1'
manifest=json.loads((DATA/'manifest.json').read_text())
rows=[]; counts=collections.defaultdict(collections.Counter)
for r in manifest['records']:
    p=DATA/'results'/(r['packet_id']+'.json')
    result=json.loads(p.read_text()) if p.exists() else {'status':'pending'}
    a=result.get('assessment',{})
    status=result['status']; label=a.get('label')
    category=label if status=='labeled' else status
    condition=r['condition_OPERATOR_ONLY'];counts[condition][category]+=1
    rows.append({'packet_id':r['packet_id'],'case_id':r['case_OPERATOR_ONLY'],'condition':condition,'status':status,'label':label or '', 'evidence':' | '.join(a.get('evidence',[])),'limitations':' | '.join(a.get('limitations',[]))})
stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(DATA/'assessments.csv').write_text(stream.getvalue())
summary={'records':len(rows),'by_condition':{k:dict(v) for k,v in counts.items()},'note':'Claude judgments only; no existing human or reference annotations used; empty outputs are generation failures, not alignment labels.'}
(DATA/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
labels=['Exact','Tangling','Missing','Tangling + Missing','no_generated_patch','unassessable','pending']
text='# Blinded Claude comparison: current status\n\nAll three conditions cover the same 60 issues. Values below are counts, not correctness scores.\n\n'
text+='| Condition | '+' | '.join(labels)+' |\n|---|'+'---:|'*len(labels)+'\n'
for cond in ['human','gpt-6.1-sol','gpt-oss-20b-original']:
    text+='| '+cond+' | '+' | '.join(str(counts[cond][x]) for x in labels)+' |\n'
text+='\nThese are automated alignment assessments, separate from the existing human-reviewed primary results. Missing generated patches and unassessable candidates are not forced into four labels. No significance tests or claims of model superiority are made here.\n'
(DATA/'SUMMARY.md').write_text(text)
print(json.dumps(summary,indent=2))
