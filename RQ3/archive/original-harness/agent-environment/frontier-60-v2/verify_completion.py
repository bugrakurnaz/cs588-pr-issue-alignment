"""Verify complete selected-case coverage and saved artifacts without inference."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    def read(path):
        return json.loads(path.read_text())
    config = read(HERE / 'campaign-config.json')
    selection_path = HERE.parent / 'sampling/selected-60.json'
    cohort = read(selection_path)
    progress = read(HERE / 'progress.json')
    assert progress['status'] == 'complete' and progress['active_case'] is None
    assert hashlib.sha256(selection_path.read_bytes()).hexdigest() == config['selection_sha256']
    assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == checksum
               for name, checksum in config['code_sha256'].items())
    expected = {r['case_id'] for r in cohort['records']}
    recorded = [r['case_id'] for r in progress['records']]
    assert len(recorded) == len(set(recorded)) == 60 and set(recorded) == expected
    results = []
    for record in progress['records']:
        case_id = record['case_id']
        out = HERE / 'results' / case_id
        case = read(HERE.parent / 'campaign-v2/cases' / (case_id + '.json'))
        audit = read(out / 'method-audit.json')
        summary = read(out / 'summary.json')
        state = read(out / 'state.json')
        invocation = read(out / 'invocation.json')
        settings = read(out / 'configuration.json')
        assert not record.get('infrastructure_error') and not audit['errors'] and all(audit['checks'].values())
        assert len(audit['checks']) == 17
        assert read(out / 'input.json')['agent_input'] == case['agent_input']
        assert read(out / 'issue.json') == case['agent_input']
        assert settings['snapshot']['base_sha'] == case['base_commit']
        assert settings['model'] == 'gpt-6.1-sol' and settings['effort'] == 'low'
        assert settings['protocol_version'] == 'frontier-60-v2'
        assert settings['environment_sha256'] == hashlib.sha256((HERE / 'ENVIRONMENT.md').read_bytes()).hexdigest()
        assert not (out / 'resumption.json').exists() and invocation['exit_code'] == 0
        assert summary['case_id'] == case_id and summary['formal_alignment_label'] is None
        assert state['container'] is None and state['volume'] is None
        artifacts = {}
        for name in ['implementation.patch', 'proposal.bundle', 'finish.json', 'gateway-requests.jsonl',
                     'method-audit.json', 'input.json', 'issue.json', 'system.txt', 'configuration.json']:
            path = out / name
            assert path.is_file(), (case_id, name)
            artifacts[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert bool((out / 'implementation.patch').stat().st_size) == summary['nonempty_patch']
        results.append(dict(case_id=case_id, artifacts_sha256=artifacts,
                            actual_platform_session_sha256=audit['source_log_sha256']))
    report = dict(verified=True, selected_case_ids_match=True, cases_verified=len(results),
        frozen_generation_code_and_selection_match=True, actual_method_checks_per_case=17,
        all_case_resources_recorded_cleaned=True, no_performance_retries_in_this_protocol=True,
        formal_alignment_labels_assigned=False, artifacts=results,
        limits='Artifact/context verification does not establish semantic correctness, prevent pretraining exposure, or make missing-dependency test failures into passes.')
    (HERE / 'completion-verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Verified 60 selected IDs, 60 artifact sets, frozen code/input hashes and 60 passing method audits.')


if __name__ == '__main__':
    main()
