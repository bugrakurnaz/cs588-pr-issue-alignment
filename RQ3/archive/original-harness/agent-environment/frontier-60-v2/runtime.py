"""Prepare/finalize arbitrary frozen sample cases, without invoking inference."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "campaign-v2"
sys.path.insert(0, str(V2))
from prepare import prepare
from dependencies import ensure
from workspace import Workspace
from native_agent import SYSTEM, dump, shell

IMAGE = "sha256:0954eb3d9712909cca07991adaec51b54879366f0a174e19f8d8e3d343b94390"


def start(case_id):
    cohort = json.loads((HERE.parent / "sampling/selected-60.json").read_text())
    assert case_id in {r["case_id"] for r in cohort["records"]}
    out = HERE / "results" / case_id
    if out.exists():
        raise FileExistsError("Attempt already exists; no overwrites")
    case = json.loads((V2 / "cases" / (case_id + ".json")).read_text())
    assert case["eligible_for_generation"]
    source, snapshot = prepare(case)
    volume, profile = ensure(source, IMAGE)
    overview = [p for p in ["src/transformers", "transformers", "pytorch_transformers",
                "pytorch_pretrained_bert", "tests", "tests/models", "docs", "examples"]
                if (source / p).is_dir()]
    guide = ('Current directory /workspace. Source roots: ' + ', '.join(overview) + '.\n'
             'Python 3.8, CPU PyTorch 2.2.2, pytest 7.4.4 and tokenizer ' + profile['tokenizers'] + ' are installed. '
             'Other dependencies are listed by python -m pip list. PYTHONPATH prioritizes /workspace/src. '
             'Network is disabled; model weights and remote datasets are unavailable. Use small local fixtures and focused tests. '
             'Use python -m pytest for tests; inspect the historical layout before selecting paths. '
             'The apply_patch command accepts Begin Patch / Update File / Add File / Delete File patches with exact unique context. '
             'The source is writable when the task begins. '
             'The final PR description is recorded by finish, outside the repository.')
    if profile.get('limitation'):
        guide += '\nEnvironment limitation: ' + profile['limitation']
    out.mkdir(parents=True)
    w = Workspace(source, IMAGE, out, volume)
    try:
        w.unlock()
        state = {k: getattr(w, k) for k in ['container', 'volume', 'dependency_volume', 'image', 'writable']}
        state.update(case_id=case_id, source=str(source), snapshot=snapshot, profile=profile,
                     commands=0, started_at=None, status='prepared', requested_model='gpt-6.1-sol')
        dump(out / 'state.json', state)
        task = json.dumps(case['agent_input'], ensure_ascii=False, indent=2)
        dump(out / 'input.json', dict(agent_input=case['agent_input'], guide=guide,
                                     input_sha256=hashlib.sha256(task.encode()).hexdigest()))
        (out / 'issue.json').write_text(task)
        (out / 'system.txt').write_text(SYSTEM + '\nENVIRONMENT GUIDE\n' + guide)
        dump(out / 'configuration.json', dict(case_id=case_id, model='gpt-6.1-sol', effort='low',
             protocol_version='frontier-60-v2',
             environment_sha256=hashlib.sha256((HERE / 'ENVIRONMENT.md').read_bytes()).hexdigest(),
             image_id=IMAGE, snapshot=snapshot, runtime_profile=profile,
             limits=dict(container_commands=40, command_seconds=90, task_seconds_checked_before_command=900,
                         controller_seconds=1100), harness='standalone clean CLI with restricted MCP gateway'))
        probe = shell(w.container, "python -c \"from pathlib import Path; p=Path('/workspace/.cs588-write-probe'); assert not p.exists(); p.write_text('probe'); assert p.read_text()=='probe'; p.unlink(); print('Container workspace write/read/delete succeeded')\"")
        dump(out / 'workspace-write-probe.json', probe)
        if probe['returncode'] != 0:
            raise RuntimeError('Container write capability probe failed before inference')
        dump(out / 'baseline-import.json', shell(w.container,
             "python -c 'import transformers,torch,tokenizers; print(transformers.__file__); print(transformers.__version__,torch.__version__,tokenizers.__version__)'"))
    except BaseException:
        w.close()
        raise
    return out


def finalize(out):
    sys.path.insert(0, str(HERE.parent / 'frontier-pilot-20261127'))
    import adapter
    adapter.folder = lambda key: out
    adapter.IMAGE = IMAGE
    adapter.finalize('frontier60')
