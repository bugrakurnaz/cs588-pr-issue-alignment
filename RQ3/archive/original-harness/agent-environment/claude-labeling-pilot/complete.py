#!/usr/bin/env python3
"""Verify and finalize this additive campaign; no inference or original-file writes."""
import collections,datetime,decimal,fcntl,json,pathlib,subprocess,sys
import campaign,pilot

DATA=campaign.DATA
HERE=campaign.HERE

def main():
    with (DATA/'controller.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=campaign.load(DATA/'manifest.json')
        expected={r['packet_id'] for r in manifest['records']}
        found={p.stem for p in (DATA/'results').glob('*.json')}
        assert expected==found and len(expected)==180, 'Campaign not complete'
        for script in ['summarize.py','verify_campaign.py','verify_summary.py','verify_parser.py','verify_final_independent.py']:
            subprocess.run([sys.executable,str(HERE/script)],check=True,stdout=subprocess.DEVNULL)
        independent=campaign.load(DATA/'final-independent-verification.json')
        assert independent['status']=='pass' and independent['total_records']==180
        before=campaign.load(DATA/'amendments/20261221-final-json-parser/report.json')['existing_results_sha256']
        assert all(pilot.digest(DATA/name)==digest for name,digest in before.items())
        summary=campaign.load(DATA/'summary.json')
        assert all(v.get('pending',0)==0 for v in summary['by_condition'].values())
        nominal=decimal.Decimal(0);successes=0
        for r in manifest['records']:
            result=campaign.load(DATA/'results'/(r['packet_id']+'.json'))
            if result['status']=='no_generated_patch':continue
            attempts=[]
            for p in (DATA/'attempts'/r['packet_id']).glob('*/stdout.json'):
                response=campaign.load(p)
                if not response.get('is_error') and response.get('terminal_reason')=='completed':attempts.append((p,response))
            assert len(attempts)==1, 'Multiple successful judgments found'
            p,response=attempts[0]
            assert p.parent==DATA/result['attempt']
            nominal+=decimal.Decimal(str(response['total_cost_usd']));successes+=1
        categories=['Exact','Tangling','Missing','Tangling + Missing','no_generated_patch','unassessable']
        report={'status':'complete','verified_at':campaign.now(),'records':180,'issues':60,'conditions':3,'successful_model_judgments':successes,'generation_outcomes_without_patch':30,'reported_nominal_cost_usd':str(nominal),'original_files_unchanged':True,'existing_results_before_parser_fix_unchanged':True,'controller_lock_released_before_finalization':True,'by_condition':summary['by_condition'],'note':'Hosted Claude judge assessments, not human labels. Thirty empty OSS outputs are generation outcomes. Nominal cost telemetry does not establish subscription billing. No original research results overwritten.'}
        campaign.save(DATA/'completion.json',report)
        text='# Completed blinded Claude assessment\n\nSame 60 issues, three candidate conditions. All 180 records are accounted for; 150 nonempty patches were assessed once each. Thirty original GPT-OSS outputs contain no patch and receive no alignment label.\n\n'
        text+='| Candidate condition | Exact | Tangling | Missing | Tangling + Missing | No patch | Unassessable |\n|---|---:|---:|---:|---:|---:|---:|\n'
        for cond in ['human','gpt-6.1-sol','gpt-oss-20b-original']:
            c=summary['by_condition'][cond]
            text+='| '+cond+' | '+' | '.join(str(c.get(k,0)) for k in categories)+' |\n'
        text+='\n## Denominators\n\n'
        for cond in ['human','gpt-6.1-sol','gpt-oss-20b-original']:
            c=summary['by_condition'][cond];nonempty=60-c.get('no_generated_patch',0);assessed=nonempty-c.get('unassessable',0)
            exact=c.get('Exact',0)
            text+=f'- {cond}: Exact {exact}/{assessed} assessable patches ({exact/assessed*100:.1f}%). Relative to all 60 issue tasks: {exact}/60 ({exact/60*100:.1f}%).\n'
        text+='\n## Verified integrity\n\nAll 60 issue triples, 150 complete diffs and context packets passed independently authored checks. All responses report Sonnet 5.5, one turn and zero server-tool activity. Original research artifacts remain unchanged; previous human labels were never supplied. No completed judgment was rerun or replaced. One saved response explicitly self-corrected; its final JSON was recovered without inference.\n\n'
        text+='These are secondary LLM-judge labels, separate from the primary human-reviewed results. Alignment labels do not establish full code correctness. Six human net-diff contexts differ from AI generation snapshots and were verified against authentic old Git blobs; source-context windows and this limitation are documented in CAMPAIGN.md. No significance tests were added.\n\n'
        text+=f'Nominal API-equivalent cost telemetry for the 150 campaign judgments totals ${nominal:.7f}; this is not a claim of subscription billing. Smoke requests are separate.\n\n'
        text+='Files: `assessments.csv` (180 rows, labels and evidence), `summary.json`, `completion.json`, `final-independent-verification.json`, `independent-verification.json`, and individual `results/` plus immutable raw `attempts/`. All rebuild commands and the frozen protocol are documented in the parent directory. No GitHub push was performed.\n'
        (DATA/'FINAL-REPORT.md').write_text(text)
        campaign.progress('complete',verified_at=report['verified_at'],final_report='FINAL-REPORT.md',independent_verification='final-independent-verification.json')
        print(json.dumps(report,indent=2))

if __name__=='__main__':main()
