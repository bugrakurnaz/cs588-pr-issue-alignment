"""Verify saved campaign completeness and method provenance without inference."""
import collections
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 selection=HERE.parent/'sampling/selected-60.json';sample=json.loads(selection.read_text());progress=json.loads((HERE/'progress.json').read_text());config=json.loads((HERE/'campaign-config.json').read_text());index=json.loads((HERE/'results-index.json').read_text())
 expected=[r['case_id'] for r in sample['records']];seen=[r['case_id'] for r in progress['records']]
 assert progress['status']=='complete' and seen==expected and len(seen)==len(set(seen))==60
 assert sha(selection)==config['selection_sha256']==index['selection_sha256']
 for n,h in config['code_sha256'].items():assert sha(ROOT/n)==h,n
 phases=collections.defaultdict(lambda:collections.Counter());errors=[];records=[];all_commands=0
 for ledger in progress['records']:
  case=ledger['case_id'];out=HERE/'results'/case;frontier=HERE.parent/'frontier-60-v2/results'/case
  def read(n):return json.loads((out/n).read_text())
  summary=read('summary.json');state=read('state.json');method=read('method-audit.json');configuration=read('configuration.json')
  for name in ['issue.json','system.txt']:
   assert (out/name).read_bytes()==(frontier/name).read_bytes(),(case,name)
  assert read('input.json')['agent_input']==json.loads((frontier/'input.json').read_text())['agent_input']
  assert configuration['snapshot']['starting_commit']==json.loads((frontier/'configuration.json').read_text())['snapshot']['starting_commit']
  assert configuration['model']=='gpt-oss:20b' and configuration['effort']=='low'
  assert state['container'] is None and state['volume'] is None
  patch=(out/'implementation.patch').read_bytes();assert bool(patch)==summary['nonempty_patch']
  assert summary['container_commands']<=40;all_commands+=summary['container_commands']
  if patch:assert (out/'proposal.bundle').is_file()
  failed=method['errors']
  if ledger.get('backend_error'):assert failed==['cli_exit_or_recorded_time_limit']
  else:assert not failed,(case,failed)
  if failed:errors.append({'case_id':case,'errors':failed,'backend_interrupted':bool(ledger.get('backend_error'))})
  phase=configuration.get('transport_revision','v1');stats=phases[phase];stats['attempts']+=1;stats['nonempty']+=bool(patch);stats['empty']+=not bool(patch);stats['backend_interrupted']+=bool(ledger.get('backend_error'));stats['submitted']+=(out/'finish.json').exists()
  backend=read('backend-requests.json');format_errors=sum(bool(x.get('model_tool_format_error')) for x in backend)
  stats['handled_model_tool_format_errors']+=format_errors
  records.append({'case_id':case,'phase':phase,'nonempty_patch':bool(patch),'issue_sha256':sha(out/'issue.json'),'system_sha256':sha(out/'system.txt'),'patch_sha256':sha(out/'implementation.patch'),'method_errors':failed,'model_tool_format_errors':format_errors})
 assert all_commands==index['totals']['container_bash_requests']
 assert sum(x['nonempty_patch'] for x in records)==index['totals']['nonempty_patches']==30
 assert len(errors)==2 and len(records)-len(errors)==index['totals']['audited_cases']==58
 for previous,current in zip(progress['records'],progress['records'][1:]):
  assert current['started_at']-previous['ended_at']>=179,'Cooling interval violated'
 report={'complete':True,'case_count':60,'unique_cases':60,'exact_frozen_order':True,'all_issue_and_system_inputs_identical_to_frontier':True,'historical_starting_commits_identical_to_frontier':True,'frozen_code_and_selection_hashes_match':True,'all_case_containers_and_volumes_cleaned':True,'minimum_cooling_interval_respected':True,'total_bash_requests':all_commands,'nonempty_patches':30,'empty_patches':30,'full_method_audits_passed':58,'recorded_backend_interrupted_attempts':errors,'phases':{k:dict(v) for k,v in phases.items()},'records':records,'scope':'Saved evidence verification only; no inference, code solution repair, alignment labeling, correctness claim, or quality retry.'}
 (HERE/'completion-verification.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2))
if __name__=='__main__':main()
