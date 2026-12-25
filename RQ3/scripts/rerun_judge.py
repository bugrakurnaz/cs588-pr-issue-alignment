"""Opt-in, isolated replay of frozen blinded Claude packets on macOS.

Default is plan-only. A fresh result is a new assessment, never a replacement
for the published reference. Account authentication stays outside this package.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def profile(work):
    home = Path.home()
    q = lambda p: json.dumps(str(p))
    text = '(version 1)\n(allow default)\n'
    for p in [ROOT, home/'Documents', home/'Downloads', home/'Desktop', home/'.codex']:
        text += f'(deny file-read* file-write* (subpath {q(p)}))\n'
    text += '(deny file-write*)\n'
    for p in [work, home/'.claude']:
        text += f'(allow file-write* (subpath {q(p)}))\n'
    text += f'(allow file-write* (literal {q(home/".claude.json")}))\n'
    text += '(allow file-write* (literal "/dev/null"))\n'
    return text


def command(binary, sb, prompt):
    return ['/usr/bin/sandbox-exec','-f',str(sb),str(binary),'-p','--safe-mode','--setting-sources','',
            '--tools','','--disable-slash-commands','--strict-mcp-config','--mcp-config','{"mcpServers":{}}',
            '--no-chrome','--no-session-persistence','--permission-mode','dontAsk',
            '--model','claude-sonnet-5-5','--effort','medium','--max-budget-usd','2',
            '--output-format','json','--system-prompt',prompt]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--packet', required=True, help='P001..P180 or all; empty outcomes are never sent')
    ap.add_argument('--output', type=Path)
    ap.add_argument('--claude', type=Path, default=shutil.which('claude'))
    ap.add_argument('--execute', action='store_true')
    a = ap.parse_args()
    records = json.loads((ROOT/'data/judge/manifest.json').read_text())['records']
    chosen = [r for r in records if a.packet == 'all' or r['packet_id'] == a.packet]
    if not chosen:
        raise ValueError('Unknown packet')
    chosen = [r for r in chosen if r['generation_outcome'] == 'nonempty_patch']
    if not a.execute:
        print(json.dumps({'mode':'PLAN ONLY; no network or inference', 'model':'claude-sonnet-5-5', 'effort':'medium',
                          'packets':[r['packet_id'] for r in chosen], 'tools':[], 'reference_labels_or_generator_identities_sent':False,
                          'requires':'macOS sandbox-exec and compatible authenticated Claude CLI'},indent=2))
        return
    if not a.output or a.output.exists():
        raise ValueError('--execute requires a fresh --output directory')
    if platform.system() != 'Darwin' or not Path('/usr/bin/sandbox-exec').is_file():
        raise RuntimeError('Original file-isolation mechanism requires macOS; no unisolated fallback')
    if not a.claude or not a.claude.is_file():
        raise FileNotFoundError('Compatible authenticated Claude CLI is required')
    a.output = a.output.resolve()
    if a.output.is_relative_to((ROOT/'data').resolve()) or a.output.is_relative_to((ROOT/'archive').resolve()):
        raise ValueError('Cannot overwrite frozen artifacts')
    a.output.mkdir(parents=True)
    prompt = (ROOT/'data/judge/prompt.txt').read_text()
    env = {k:v for k,v in os.environ.items() if k in {'HOME','PATH','USER','LOGNAME','SHELL','LANG'}}
    env.update(DISABLE_AUTOUPDATER='1', CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1')
    with tempfile.TemporaryDirectory(prefix='rq3-blinded-judge-') as tmp:
        work = Path(tmp)
        os.chmod(work,0o700)
        sb = work/'isolation.sb'
        sb.write_text(profile(work))
        for packet in chosen:
            pid = packet['packet_id']
            # Load only the blinded packet; no generator metadata/reference label
            # enters the work directory, model input or subprocess environment.
            text = (ROOT/f'data/judge/packets/{pid}.json').read_text()
            (work/'packet.json').write_text(text)
            forbidden = subprocess.run(['/usr/bin/sandbox-exec','-f',str(sb),'/bin/cat',str(ROOT/'data/labels/paired-labels.csv')],capture_output=True,text=True)
            writable = subprocess.run(['/usr/bin/sandbox-exec','-f',str(sb),'/bin/cat',str(work/'packet.json')],capture_output=True,text=True)
            assert forbidden.returncode != 0 and 'Operation not permitted' in forbidden.stderr
            assert writable.returncode == 0 and writable.stdout == text
            cmd = command(a.claude, sb, prompt)
            env['TMPDIR'] = str(work)
            started = time.time()
            response = subprocess.run(cmd, input=text, text=True, capture_output=True, cwd=work, env=env, timeout=600)
            (a.output/f'{pid}.stdout.json').write_text(response.stdout)
            (a.output/f'{pid}.stderr.txt').write_text(response.stderr)
            (a.output/f'{pid}.execution.json').write_text(json.dumps({'packet_id':pid,'started_at':started,'ended_at':time.time(),
                'returncode':response.returncode,'source_read_denied':True,'only_blinded_packet_sent':True,'new_assessment_not_original':True},indent=2)+'\n')
            if response.returncode:
                raise RuntimeError('Judge failed or reached a usage limit; stopping without retries')
            raw = json.loads(response.stdout)
            if raw.get('is_error'):
                raise RuntimeError('Judge returned an error; stopping without retries')
            parser_path = ROOT/'archive/original-harness/agent-environment/claude-labeling-pilot/response_parser.py'
            spec = importlib.util.spec_from_file_location('recorded_response_parser', parser_path)
            parser = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(parser)
            assessment, info = parser.extract(raw['result'], pid)
            (a.output/f'{pid}.assessment.json').write_text(json.dumps({'assessment':assessment,'parser':info},indent=2)+'\n')
    print('New responses saved:', a.output)


if __name__ == '__main__':
    main()
