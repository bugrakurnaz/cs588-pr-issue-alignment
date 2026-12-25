"""One fresh local-model Codex agent at a time; immutable selection, no retries."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from runtime import start, finalize
from audit import audit
from local_backend import guard, unload, capture_requests, snapshot, approve_readiness, stop_services, BackendAttemptFailure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STOP = False


def interrupted(signum, frame):
    global STOP
    STOP = True


def write_progress(data):
    target = HERE / 'progress.json'
    temporary = target.with_suffix('.partial')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(target)


def main():
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    with (HERE / 'campaign.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selection = HERE.parent / 'sampling/selected-60.json'
        manifest = json.loads(selection.read_text())
        config = json.loads((HERE / 'campaign-config.json').read_text())
        assert hashlib.sha256(selection.read_bytes()).hexdigest() == config['selection_sha256']
        for relative, checksum in config['code_sha256'].items():
            assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == checksum, relative
        progress = json.loads((HERE / 'progress.json').read_text()) if (HERE / 'progress.json').exists() else dict(
            status='running', started_at=time.time(), selection_sha256=config['selection_sha256'], records=[])
        if progress['status'] == 'needs_review':
            raise RuntimeError('Review and explicitly resolve infrastructure failure before continuing')
        done = {r['case_id'] for r in progress['records']}
        if len(done) >= config.get('readiness_gate_after',3) and not (HERE / 'READINESS-APPROVED.json').exists():
            progress['status'] = 'awaiting_three_case_review'; write_progress(progress); return
        for record in manifest['records']:
            case_id = record['case_id']
            if case_id in done:
                continue
            if STOP or (HERE / 'STOP').exists():
                progress['status'] = 'stopped_before_next_case'; write_progress(progress); return
            if (HERE / 'results' / case_id).exists():
                raise RuntimeError('Existing unledgered attempt requires review: ' + case_id)
            progress.update(status='running', active_case=case_id); write_progress(progress)
            guard(config)
            print('START ' + case_id, flush=True)
            result = dict(case_id=case_id, started_at=time.time())
            out = HERE / 'results' / case_id
            fatal = False
            try:
                start(case_id)
                snapshot(out / 'resource-before.json')
                env = dict(os.environ, CS588_FRONTIER_OUT=str(out))
                with (out / 'controller.log').open('w') as stream:
                    child = subprocess.run([sys.executable, str(HERE / 'launch.py'), 'run'],
                        env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=1250)
                result['launcher_exit_code'] = child.returncode
                state = json.loads((out / 'state.json').read_text())
                if state['status'] in ['prepared', 'working']:
                    state['status'] = 'agent_ended_without_finish'
                    (out / 'state.json').write_text(json.dumps(state, indent=2) + '\n')
                unload()
                snapshot(out / 'resource-after-inference.json')
                capture_requests(out)
                finalize(out)
                method = audit(out)
                result.update(summary=json.loads((out / 'summary.json').read_text()),
                              method_audit_errors=method['errors'])
                fatal = child.returncode != 0 or bool(method['errors'])
            except BackendAttemptFailure as error:
                result['backend_error']=str(error)
                finalize(out)
                method=audit(out)
                result.update(summary=json.loads((out/'summary.json').read_text()),method_audit_errors=method['errors'])
                fatal=bool([e for e in method['errors'] if e!='cli_exit_or_recorded_time_limit'])
                recent=progress['records'][-4:]+[result]
                if sum(bool(r.get('backend_error')) for r in recent)>=3 or (len(recent)>=2 and all(r.get('backend_error') for r in recent[-2:])):
                    fatal=True
                    result['circuit_breaker']='Repeated backend failures require environment review'
            except BaseException as error:
                fatal = True
                result['infrastructure_error'] = type(error).__name__ + ': ' + str(error)
                (HERE / 'last-error.txt').write_text(traceback.format_exc())
                try:
                    unload()
                except Exception as cleanup_error:
                    result['model_unload_error']=str(cleanup_error)
                if (out / 'state.json').exists():
                    state = json.loads((out / 'state.json').read_text())
                    if state.get('container'):
                        try:
                            finalize(out)
                        except BaseException:
                            # Preserve state for operator recovery; do not erase an unsuccessful attempt.
                            result['cleanup_requires_review'] = True
            result['ended_at'] = time.time()
            progress['records'].append(result)
            progress.update(active_case=None, status='needs_review' if fatal else 'cooling', updated_at=time.time())
            write_progress(progress)
            paths = [str(HERE.relative_to(ROOT) / 'progress.json')]
            if out.exists(): paths.append(str(out.relative_to(ROOT)))
            if (HERE / 'last-error.txt').exists(): paths.append(str((HERE / 'last-error.txt').relative_to(ROOT)))
            subprocess.run(['git', 'add', '--', *paths], cwd=ROOT, check=True)
            subprocess.run(['git', 'commit', '-m', 'Record GPT-OSS Codex sample attempt ' + case_id], cwd=ROOT, check=True)
            print('END ' + case_id + ' ' + progress['status'], flush=True)
            if fatal:
                return
            if len(progress['records']) == config.get('readiness_gate_after',3) and not (HERE / 'READINESS-APPROVED.json').exists():
                approve_readiness(progress)
                subprocess.run(['git','add',str(HERE.relative_to(ROOT) / 'READINESS-APPROVED.json')],cwd=ROOT,check=True)
                subprocess.run(['git','commit','-m','Approve GPT-OSS queue from three-case environment audits'],cwd=ROOT,check=True)
            if len(progress['records']) < 60:
                for _ in range(config['cooldown_seconds']):
                    if STOP or (HERE / 'STOP').exists():
                        progress['status'] = 'stopped_before_next_case'; write_progress(progress); return
                    time.sleep(1)
        progress.update(status='complete', completed_at=time.time()); write_progress(progress)
        subprocess.run(['git', 'add', str(HERE.relative_to(ROOT) / 'progress.json')], cwd=ROOT, check=True)
        subprocess.run([sys.executable,str(HERE/'compile_results.py')],cwd=ROOT,check=True)
        subprocess.run(['git','add',str(HERE.relative_to(ROOT) / 'results-index.json'),str(HERE.relative_to(ROOT) / 'RESULTS.md')],cwd=ROOT,check=True)
        subprocess.run(['git', 'commit', '-m', 'Complete 60-case GPT-OSS Codex campaign'], cwd=ROOT, check=True)
        stop_services()


if __name__ == '__main__':
    main()
