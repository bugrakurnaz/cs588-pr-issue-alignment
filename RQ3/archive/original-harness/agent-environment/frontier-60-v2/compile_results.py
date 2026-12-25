"""Compile local artifacts without grading alignment or re-running generation."""
import collections
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    selection_path = HERE.parent / 'sampling/selected-60.json'
    cohort = json.loads(selection_path.read_text())
    progress = json.loads((HERE / 'progress.json').read_text())
    expected = {r['case_id'] for r in cohort['records']}
    seen = [r['case_id'] for r in progress['records']]
    assert len(seen) == len(set(seen)) and set(seen) <= expected
    rows = []
    for record in progress['records']:
        out = HERE / 'results' / record['case_id']
        def read(name):
            path = out / name
            return json.loads(path.read_text()) if path.exists() else None
        summary, audit, baseline = read('summary.json'), read('method-audit.json'), read('baseline-import.json')
        ledger_path = out / 'gateway-requests.jsonl'
        requests = [json.loads(s) for s in ledger_path.read_text().splitlines()] if ledger_path.exists() else []
        hashes = {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                  for name in ['implementation.patch', 'issue.json', 'system.txt', 'configuration.json',
                               'gateway-requests.jsonl', 'method-audit.json'] if (out / name).exists()}
        rows.append(dict(case_id=record['case_id'], summary=summary,
            actual_method_audit_errors=audit['errors'] if audit else ['audit_missing'],
            baseline_import_returncode=baseline.get('returncode') if baseline else None,
            baseline_import_output=baseline.get('output') if baseline and baseline.get('returncode') else None,
            submission=read('finish.json'), infrastructure_error=record.get('infrastructure_error'),
            gateway_error_count=sum(bool(r['result'].get('error')) for r in requests),
            hashes=hashes))
    complete = set(seen) == expected and progress['status'] == 'complete'
    totals = dict(selected=60, recorded=len(rows),
        statuses=dict(collections.Counter(r['summary']['status'] if r['summary'] else 'infrastructure_failure' for r in rows)),
        nonempty_patches=sum(bool(r['summary'] and r['summary']['nonempty_patch']) for r in rows),
        empty_patches=sum(bool(r['summary'] and not r['summary']['nonempty_patch']) for r in rows),
        container_bash_requests=sum(r['summary']['container_commands'] for r in rows if r['summary']),
        audited_cases=sum(not r['actual_method_audit_errors'] for r in rows),
        baseline_import_failures=sum(r['baseline_import_returncode'] not in [0, None] for r in rows))
    report = dict(complete=complete, queue_status=progress['status'], totals=totals,
        selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        unrecorded_case_ids=sorted(expected-set(seen)), records=rows,
        interpretation='Generation evidence only. Submissions, nonempty patches and passing focused tests do not establish issue resolution or formal alignment. Earlier protocol and pilot outcomes are preserved separately, not pooled.')
    (HERE / 'results-index.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['# GPT-6.1 Sol generation results', '',
        'Status: ' + ('complete' if complete else 'in progress; not final') + '.', '',
        '| Measure | Count |', '| --- | ---: |']
    for k in ['selected', 'recorded', 'nonempty_patches', 'empty_patches', 'container_bash_requests', 'audited_cases', 'baseline_import_failures']:
        lines.append('| ' + k.replace('_', ' ') + ' | ' + str(totals[k]) + ' |')
    lines += ['', 'Statuses: ' + json.dumps(totals['statuses'], sort_keys=True) + '.', '',
        report['interpretation'], '',
        'Use results-index.json for per-case hashes, agent-reported checks and actual environment limitations. The frozen proportional sample and enriched environment prompt are unchanged. Two selected cases have known prior frontier-development exposure. Root artifacts remain local; no push or upstream PR publication was performed.', '']
    (HERE / 'RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps(dict(complete=complete, totals=totals), indent=2))


if __name__ == '__main__':
    main()
