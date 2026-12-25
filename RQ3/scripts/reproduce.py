"""Offline RQ3 reproduction from saved evidence; Python standard library only."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import html
import json
import math
from pathlib import Path
import random

from workbook import read_book

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
LABELS = ['Exact', 'Tangling', 'Missing', 'Tangling + Missing']
ENDPOINTS = {'exact': {'Exact'}, 'any_tangling': {'Tangling', 'Tangling + Missing'}}
SEED, RESAMPLES = 20261220, 10000
load = lambda p: json.loads(p.read_text())
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def norm(label):
    if label in {'Missing and Tangling', 'Missing + Tangling', 'Tangling and Missing'}:
        return 'Tangling + Missing'
    return label


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')


def csv_write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def quantile(values, p):
    s = sorted(values)
    at = (len(s) - 1) * p
    lo, hi = math.floor(at), math.ceil(at)
    return s[lo] + (s[hi] - s[lo]) * (at - lo)


def mcnemar(a, b):
    n = a + b
    return min(Fraction(1), Fraction(2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)), 2 ** n)) if n else Fraction(1)


def paired(cases, stratified=False):
    groups = [[i for i, r in enumerate(cases) if r['human_pr_final_label'] == label] for label in LABELS]
    vectors = {name: [int(r['generated_pr_final_label'] in positive) - int(r['human_pr_final_label'] in positive)
                      for r in cases] for name, positive in ENDPOINTS.items()}
    rng = random.Random(SEED)
    n = len(cases)
    values = {name: [] for name in ENDPOINTS}
    for _ in range(RESAMPLES):
        ix = ([g[rng.randrange(len(g))] for g in groups for _ in g] if stratified
              else [rng.randrange(n) for _ in range(n)])
        for name, v in vectors.items():
            values[name].append(sum(v[i] for i in ix) / n)
    endpoints = []
    for name, positive in ENDPOINTS.items():
        table = Counter((int(r['human_pr_final_label'] in positive), int(r['generated_pr_final_label'] in positive)) for r in cases)
        human, ai = table[1, 0] + table[1, 1], table[0, 1] + table[1, 1]
        row = dict(endpoint=name, n=n, human_count=human, ai_count=ai,
                   difference_percentage_points=100 * (ai - human) / n,
                   bootstrap_95_ci_percentage_points=[100 * quantile(values[name], p) for p in (.025, .975)],
                   paired_table_rows_human_0_1_cols_ai_0_1=[[table[h, a] for a in (0, 1)] for h in (0, 1)])
        if not stratified:
            row['mcnemar_two_sided_p'] = float(mcnemar(table[1, 0], table[0, 1]))
        endpoints.append(row)
    if not stratified:
        previous = 0
        for rank, row in enumerate(sorted(endpoints, key=lambda x: x['mcnemar_two_sided_p'])):
            previous = max(previous, min(1, (len(endpoints) - rank) * row['mcnemar_two_sided_p']))
            row['mcnemar_holm_adjusted_p'] = previous
    return dict(n=n, seed=SEED, bootstrap_resamples=RESAMPLES, fixed_original_label_strata=stratified,
                stratum_sizes=list(map(len, groups)), endpoints=endpoints)


def verify_sample():
    sample = load(DATA / 'cohort/selected-60.json')
    frame = load(DATA / 'cohort/frame-audit.json')['records']
    eligible = [r for r in frame if r['eligible']]
    assert len(frame) == 194 and len(eligible) == 186
    counts = [sum(norm(r['final_label']) == l for r in eligible) for l in LABELS]
    exact = [Fraction(60 * count, len(eligible)) for count in counts]
    quotas = list(map(int, exact))
    order = sorted(range(4), key=lambda i: (-(exact[i] - quotas[i]), i))
    for i in order[:60 - sum(quotas)]:
        quotas[i] += 1
    rng = random.Random(sample['seed'])
    selected = []
    for label, quota in zip(LABELS, quotas):
        pool = sorted((r for r in eligible if norm(r['final_label']) == label), key=lambda r: r['case_id'])
        selected.extend(rng.sample(pool, quota))
    assert sorted(r['case_id'] for r in selected) == sorted(r['case_id'] for r in sample['records'])
    assert [sum(norm(r['final_label']) == l for r in sample['records']) for l in LABELS] == quotas
    return sample, dict(original_pairs=len(frame), eligible_pairs=len(eligible), selected_pairs=60,
                        seed=sample['seed'], quotas=dict(zip(LABELS, quotas)), selection_reproduced=True)


def labels_and_votes(sample):
    mapping = load(DATA / 'cohort/case-map.json')
    public_to_case = {r['public_id']: r['case_id_OPERATOR_ONLY'] for r in mapping}
    original = {r['case_id']: r for r in sample['records']}
    votes = load(DATA / 'labels/initial-votes.json')['cases']
    decisions = {r['case_id']: r for r in load(DATA / 'labels/adjudications.json')['decisions']}
    assert len(votes) == 60 and len(decisions) == 13
    assert {v['case_id'] for v in votes if not v['agreement']} == set(decisions)
    reviewer_counts = Counter()
    for letter in 'ABCD':
        book = read_book(DATA / f'labels/reviewers/initial/REVIEWER_{letter}.xlsx')['Votes']['cells']
        observed = {cell['value']: norm(book['E' + key[1:]]['value']) for key, cell in book.items()
                    if key.startswith('B') and cell['value'] in public_to_case}
        assert len(observed) == 30
        for v in votes:
            for k in (1, 2):
                if v['reviewer_' + str(k)] == letter:
                    assert observed[v['case_id']] == norm(v['label_' + str(k)])
                    reviewer_counts[letter] += 1
    assert set(reviewer_counts.values()) == {30}
    human = read_book(DATA / 'labels/original-human-labels.xlsx')['PR Issue Pairs']['cells']
    assert human['J1']['value'] == 'Final Label'
    reference = {(int(c['value']), int(human['B' + k[1:]]['value'])): norm(human['J' + k[1:]]['value'])
                 for k, c in human.items() if k.startswith('A') and c['value'].isdigit()
                 and human.get('B' + k[1:], {}).get('value', '').isdigit()}
    assert len(reference) == 194
    with (DATA / 'labels/paired-labels.csv').open(encoding='utf-8-sig', newline='') as f:
        cases = sorted(csv.DictReader(f), key=lambda r: r['case_id'])
    vote_map = {v['case_id']: v for v in votes}
    for case in cases:
        cid, row = case['case_id'], original[public_to_case[case['case_id']]]
        pair = (row['pr_id'], row['issue_id'])
        if row['workbook_ids_reversed']:
            pair = pair[::-1]
        assert reference[pair] == case['human_pr_final_label'] == norm(row['final_label'])
        v = vote_map[cid]
        if v['agreement']:
            assert norm(v['label_1']) == norm(v['label_2'])
            final = norm(v['label_1'])
        else:
            d = decisions[cid]
            assert d['original_votes'] == {'REVIEWER ' + v['reviewer_1']: v['label_1'], 'REVIEWER ' + v['reviewer_2']: v['label_2']}
            final = norm(d['final_label'])
        assert final == case['generated_pr_final_label']
        case['historical_case_id'] = public_to_case[cid]
    assert len(cases) == len({c['case_id'] for c in cases}) == len({c['issue_id'] for c in cases}) == 60
    return cases, dict(reviewers=dict(reviewer_counts), votes=120, initial_agreements=47,
                       adjudicated_disagreements=13, unresolved=0,
                       human_label_source='Original study workbook: PR Issue Pairs / J: Final Label')


def generation(cases):
    all_rows, summaries = [], {}
    for condition in ['sol', 'oss']:
        rows = []
        for case in cases:
            p = DATA / f'generation/{condition}' / case['case_id']
            cfg, summary, baseline, regression, inv, audit = [load(p / name) for name in
                ['configuration.json', 'summary.json', 'baseline-import.json', 'independent-regression.json', 'invocation.json', 'method-audit.json']]
            assert cfg['limits'] == dict(container_commands=40, command_seconds=90, task_seconds_checked_before_command=900, controller_seconds=1100)
            assert cfg['effort'] == 'low'
            nonempty = bool((p / 'implementation.patch').read_bytes())
            assert nonempty == summary['nonempty_patch']
            ledger = [json.loads(s) for s in (p / 'gateway-requests.jsonl').read_text().splitlines() if s.strip()] if (p / 'gateway-requests.jsonl').exists() else []
            assert sum(r['command_executed'] for r in ledger) == summary['container_commands'] <= 40
            usage = audit.get('platform_token_counters') or {}
            rows.append(dict(case_id=case['case_id'], condition=condition, nonempty_patch=nonempty,
                             status=summary['status'], commands=summary['container_commands'],
                             syntax_passed=summary['syntax_passed'], diff_check_passed=summary['diff_check_passed'],
                             import_returncode=baseline['returncode'], regression_status=regression['status'],
                             baseline_test_returncode=regression.get('baseline', {}).get('returncode'),
                             candidate_test_returncode=regression.get('candidate_with_original_tests', {}).get('returncode'),
                             cli_elapsed_seconds=inv['ended_at'] - inv['started_at'],
                             backend_or_cli_interrupted=inv.get('exit_code') != 0,
                             method_audit_passed=not audit['errors'], total_reported_tokens=usage.get('total_tokens')))
            if condition == 'oss':
                sol = DATA / 'generation/sol' / case['case_id']
                assert load(p / 'issue.json') == load(sol / 'issue.json')
                assert (p / 'system.txt').read_bytes() == (sol / 'system.txt').read_bytes()
                assert cfg['snapshot']['base_sha'] == load(sol / 'configuration.json')['snapshot']['base_sha']
        all_rows.extend(rows)
        summaries[condition] = dict(tasks=len(rows), nonempty_patches=sum(r['nonempty_patch'] for r in rows),
            no_patch=sum(not r['nonempty_patch'] for r in rows), explicit_submissions=sum(r['status'] == 'submitted' for r in rows),
            syntax_passed=sum(r['syntax_passed'] for r in rows), diff_check_passed=sum(r['diff_check_passed'] for r in rows),
            core_import_failures=sum(r['import_returncode'] != 0 for r in rows),
            method_audits_passed=sum(r['method_audit_passed'] for r in rows),
            interrupted_attempts=sum(r['backend_or_cli_interrupted'] for r in rows),
            test_statuses=dict(Counter(r['regression_status'] for r in rows)),
            commands_total=sum(r['commands'] for r in rows),
            commands_median=quantile([r['commands'] for r in rows], .5),
            elapsed_seconds_total=sum(r['cli_elapsed_seconds'] for r in rows))
    return summaries, all_rows


def exploratory(cases):
    manifest = load(DATA / 'judge/manifest.json')
    assert manifest['model'] == 'claude-sonnet-5-5' and manifest['effort'] == 'medium'
    assert digest(DATA / 'judge/prompt.txt') == manifest['prompt_sha256']
    assert len(manifest['records']) == 180
    public = {c['historical_case_id']: c['case_id'] for c in cases}
    manual = {c['case_id']: c['generated_pr_final_label'] for c in cases}
    counts = {c: Counter() for c in ['human', 'gpt-6.1-sol', 'gpt-oss-20b-original']}
    per_case, agreeing = [], 0
    for r in manifest['records']:
        pid, condition = r['packet_id'], r['condition_OPERATOR_ONLY']
        cid = public[r['case_OPERATOR_ONLY']]
        result = load(DATA / f'judge/results/{pid}.json')
        if condition == 'human':
            source = DATA / f'human-prs/{cid}.diff'
        else:
            folder = 'sol' if condition == 'gpt-6.1-sol' else 'oss'
            source = DATA / f'generation/{folder}/{cid}/implementation.patch'
        assert digest(source) == r['source_sha256']
        if r['generation_outcome'] == 'no_generated_patch':
            assert result['status'] == 'no_generated_patch' and not source.read_bytes()
            label = 'No generated patch'
        else:
            packet_path = DATA / f'judge/packets/{pid}.json'
            assert digest(packet_path) == r['packet_sha256']
            packet = load(packet_path)
            assert set(packet) == {'packet_id', 'issue', 'patch', 'historical_source'}
            assert packet['issue'] == load(DATA / f'generation/sol/{cid}/issue.json')
            response = load(DATA / f'judge/responses/{pid}.json')
            assert response['num_turns'] == 1 and not response['is_error']
            assert response['terminal_reason'] == 'completed'
            assert result['status'] == 'labeled' and result['assessment']['assessable']
            assessment = result['assessment']
            decoder, parsed = json.JSONDecoder(), []
            for offset, char in enumerate(response['result']):
                if char == '{':
                    try:
                        obj, _ = decoder.raw_decode(response['result'], offset)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and obj.get('packet_id') == pid and 'assessable' in obj:
                        parsed.append(obj)
            assert assessment in parsed, 'Saved assessment is not present in the archived model response'
            label = norm(assessment['label'])
            assert label == {(False,False):'Exact', (False,True):'Tangling', (True,False):'Missing', (True,True):'Tangling + Missing'}[(assessment['missing'], assessment['tangling'])]
            assert label in LABELS
            if condition == 'gpt-6.1-sol':
                agreeing += label == manual[cid]
        counts[condition][label] += 1
        per_case.append(dict(case_id=cid, packet_id=pid, condition=condition, label=label))
    assert all(sum(c.values()) == 60 for c in counts.values())
    return dict(denominator_per_condition=60, counts={k: {l: v[l] for l in LABELS + ['No generated patch']} for k, v in counts.items()},
                nonempty_assessments=sum(sum(v[l] for l in LABELS) for v in counts.values()),
                sol_agreement_with_primary_human_labels=agreeing,
                scope='Exploratory common automated rater; distinct from primary human review. No patch is a generation outcome, not an alignment label.'), per_case


def verify_expected(primary, stratified, gen):
    for report, filename in [(primary, 'primary-paired.json'), (stratified, 'stratified-paired.json')]:
        expected = load(ROOT / 'expected' / filename)
        for actual, reference in zip(report['endpoints'], expected['endpoints']):
            for key, value in actual.items():
                if key in reference:
                    assert value == reference[key], (filename, key, value, reference[key])
    expected = load(ROOT / 'expected/sol-generation.json')['counts']
    for new, old in [('tasks','recorded'), ('nonempty_patches','nonempty'), ('syntax_passed','syntax_passed'),
                     ('diff_check_passed','diff_check_passed'), ('core_import_failures','core_import_failures'), ('method_audits_passed','method_audits_passed')]:
        assert gen['sol'][new] == expected[old]


def make_report(out, primary, stratified, generation_summary, exp, distributions):
    lines = ['# Reproduced RQ3 results', '', 'Primary alignment labels are human-reviewed. Automated-rater results are a separate exploratory analysis.', '',
             '## Primary four-class distribution', '', '| Label | Human | Sol |', '| --- | ---: | ---: |']
    for label in LABELS:
        h, a = [distributions[k].get(label, 0) for k in ['human_pr_final_label', 'generated_pr_final_label']]
        lines.append(f'| {label} | {h} ({100*h/60:.1f}%) | {a} ({100*a/60:.1f}%) |')
    lines += ['', '## Primary paired comparisons', '', '| Outcome | AI minus human (pp) | Pooled 95% CI (pp) | Exact McNemar p | Holm p |', '| --- | ---: | --- | ---: | ---: |']
    for e in primary['endpoints']:
        lo, hi = e['bootstrap_95_ci_percentage_points']
        lines.append(f"| {e['endpoint']} | {e['difference_percentage_points']:+.1f} | [{lo:.1f}, {hi:.1f}] | {e['mcnemar_two_sided_p']:.4f} | {e['mcnemar_holm_adjusted_p']:.4f} |")
    lines += ['', 'Neither primary test is significant. This is not evidence of equivalence, functional correctness or a causal model advantage.', '', '## Stratified paired bootstrap', '']
    for e in stratified['endpoints']:
        lo, hi = e['bootstrap_95_ci_percentage_points']
        lines.append(f"- {e['endpoint']}: 95% CI [{lo:.1f}, {hi:.1f}] pp.")
    lines += ['', 'These intervals condition on the original human-label composition; uncertainty is sensitive to resampling assumptions. The singleton combined stratum cannot estimate within-stratum variation.', '',
              '## Saved generation evidence', '', '| Condition | Tasks | Nonempty | No patch | Interrupted |', '| --- | ---: | ---: | ---: | ---: |']
    for name, row in generation_summary.items():
        lines.append(f"| {name} | {row['tasks']} | {row['nonempty_patches']} | {row['no_patch']} | {row['interrupted_attempts']} |")
    lines += ['', 'Generation outcomes include runtime effects. Two OSS attempts were interrupted; the tool-format validation adapter changed after the first three tasks. A nonempty patch is not a solved-issue count.', '',
              '## Exploratory Claude assessments', '', '| Label/outcome | Human | Sol | OSS |', '| --- | ---: | ---: | ---: |']
    for label in LABELS + ['No generated patch']:
        lines.append('| ' + label + ' | ' + ' | '.join(str(exp['counts'][c][label]) for c in ['human','gpt-6.1-sol','gpt-oss-20b-original']) + ' |')
    lines += ['', f"All-task denominator: 60 per condition. {exp['nonempty_assessments']} nonempty patches were assessed. Claude agrees with primary human Sol labels on {exp['sol_agreement_with_primary_human_labels']}/60 cases. Automated judgments are not ground truth.", '',
              'No model calls, Docker execution, network access, or annotation changes are performed by this reproduction command.']
    (out / 'RESULTS.md').write_text('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=ROOT / 'generated/analysis')
    args = ap.parse_args()
    out = args.output.resolve()
    assert not out.is_relative_to(DATA.resolve()) and not out.is_relative_to((ROOT / 'expected').resolve())
    out.mkdir(parents=True, exist_ok=True)
    sample, sampling = verify_sample()
    cases, annotation = labels_and_votes(sample)
    primary, stratified = paired(cases), paired(cases, True)
    gen, gen_rows = generation(cases)
    exp, exp_rows = exploratory(cases)
    verify_expected(primary, stratified, gen)
    distributions = {key: dict(Counter(c[key] for c in cases)) for key in ['human_pr_final_label','generated_pr_final_label']}
    assert distributions['human_pr_final_label'] == dict(zip(LABELS, [41,10,8,1]))
    assert distributions['generated_pr_final_label'] == dict(zip(LABELS, [48,3,7,2]))
    for filename, obj in [('sampling.json', sampling), ('annotation.json', annotation), ('distributions.json', distributions),
                          ('primary-paired.json', primary), ('stratified-paired.json', stratified),
                          ('generation.json', gen), ('exploratory.json', exp)]:
        save(out / filename, obj)
    csv_write(out / 'paired-cases.csv', cases)
    csv_write(out / 'generation-cases.csv', gen_rows)
    csv_write(out / 'automated-assessments.csv', sorted(exp_rows, key=lambda r: (r['case_id'], r['condition'])))
    make_report(out, primary, stratified, gen, exp, distributions)
    print(json.dumps({'status':'PASS', 'selected':60, 'initial_votes':120, 'adjudications':13,
                      'saved_model_attempts':120, 'automated_assessments':exp['nonempty_assessments'],
                      'output':str(out), 'network_or_inference':False}, indent=2))


if __name__ == '__main__':
    main()
