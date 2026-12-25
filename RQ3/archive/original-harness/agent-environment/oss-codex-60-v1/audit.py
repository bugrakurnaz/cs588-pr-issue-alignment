"""Audit actual platform context/tool metadata; never export internal reasoning."""
import hashlib
import json
from pathlib import Path
import re


def audit(out):
    def read(name):
        return json.loads((out / name).read_text())
    invocation = read('invocation.json')
    tid = invocation.get('thread_id')
    if not tid:
        raise RuntimeError('No thread ID: infrastructure failure; stop campaign')
    paths = list((out.parents[1] / '.runtime/sessions').glob('*/*/*/*' + tid + '.jsonl'))
    assert len(paths) == 1, 'Cannot uniquely identify platform session'
    raw = paths[0].read_bytes()
    events = [json.loads(s) for s in raw.decode().splitlines()]
    meta = next(e['payload'] for e in events if e.get('type') == 'session_meta')
    base = meta.get('base_instructions', {})
    base = base.get('text', '') if isinstance(base, dict) else str(base)
    expected = read('input.json')['agent_input']
    models, efforts, contexts, unexpected, markers = set(), set(), [], [], []
    found_issue, found_guidance, usage = False, False, None
    guidance = (out.parents[1] / 'ENVIRONMENT.md').read_text()
    forbidden = ['MEMORY_SUMMARY', 'memory_summary.md', 'PROMPT_REVIEW.md',
                 'frontier-pilot-20261127', 'Group_6__', 'selected-60.json', 'Final Label']
    for event in events:
        p = event.get('payload', {})
        if event.get('type') == 'turn_context':
            models.add(p.get('model')); efforts.add(p.get('effort'))
        if event.get('type') == 'event_msg' and p.get('type') == 'token_count':
            usage = p.get('info', {}).get('total_token_usage')
        if event.get('type') == 'response_item' and p.get('type') == 'message' and p.get('role') in ['system', 'developer', 'user']:
            text = '\n'.join(v.get('text', '') for v in p.get('content', []) if isinstance(v, dict))
            found_guidance |= p.get('role') == 'developer' and guidance in text
            markers.extend(s for s in forbidden if s in text)
            try:
                found_issue |= json.loads(text) == expected
            except (ValueError, TypeError):
                pass
            contexts.append(dict(role=p.get('role'), characters=len(text), sha256=hashlib.sha256(text.encode()).hexdigest()))
        if event.get('type') == 'response_item' and p.get('type') in ['function_call', 'custom_tool_call']:
            code = str(p.get('input', p.get('arguments', '')))
            names = re.findall(r'tools\.([A-Za-z0-9_]+)\s*\(', code)
            if p.get('name') != 'exec' or any(n not in ['mcp__experiment__bash', 'mcp__experiment__finish'] for n in names):
                unexpected.append(dict(name=p.get('name'), nested_calls=names, sha256=hashlib.sha256(code.encode()).hexdigest()))
    ledger = [json.loads(s) for s in (out / 'gateway-requests.jsonl').read_text().splitlines()] if (out / 'gateway-requests.jsonl').exists() else []
    cli = [json.loads(s) for s in (out / 'cli-events.jsonl').read_text().splitlines()]
    completed = [e['item'] for e in cli if e.get('type') == 'item.completed' and e.get('item', {}).get('type') == 'mcp_tool_call']
    signature = lambda e: json.dumps([e['tool'], e['arguments']], sort_keys=True)
    state = read('state.json'); iso = read('source-isolation.json')
    isolation = [json.loads(s) for s in (out / 'isolation.jsonl').read_text().splitlines()]
    checks = dict(frozen_system_exact=base == (out / 'system.txt').read_text(),
        enriched_environment_in_actual_developer_context=found_guidance,
        preinference_container_write_probe_passed=read('workspace-write-probe.json')['returncode'] == 0,
        original_issue_exact=found_issue, forbidden_project_markers_absent=not markers,
        model_gpt_oss=models == {'gpt-oss:20b'}, effort_low=efforts == {'low'},
        allowed_outer_and_nested_tools=not unexpected,
        tool_ledgers_match=[signature(e) for e in ledger] == [signature(e) for e in completed],
        command_count_matches=sum(e['command_executed'] for e in ledger) == state['commands'],
        command_cap_respected=state['commands'] <= 40,
        fresh_one_commit_source=iso['commit_count'] == 1 and not iso['remotes'] and not iso['working_tree_status'],
        network_disabled=all(e['network'] == 'none' for e in isolation),
        no_host_bind_mounts=all(m['Type'] == 'volume' for e in isolation for m in e['mounts']),
        nonroot=all(e['user'] in ['agent', '1000', '1000:1000'] for e in isolation),
        case_resources_cleaned=state['container'] is None and state['volume'] is None,
        cli_exit_or_recorded_time_limit=invocation.get('exit_code') == 0 or invocation.get('controller_deadline_reached') is True)
    report = dict(checks=checks, errors=[k for k, v in checks.items() if not v],
        forbidden_markers_found=markers, unexpected_tools=unexpected,
        source_log_file=paths[0].name, source_log_sha256=hashlib.sha256(raw).hexdigest(),
        thread_id=tid, context_metadata=contexts, platform_token_counters=usage,
        scope='Method audit only. Submission, patch presence, tests and semantic success are separate outcomes. No assertion about pretraining exposure.')
    (out / 'method-audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
