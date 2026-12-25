"""Issue-independent regression checks against unchanged historical tests.

These checks describe available evidence; they never assign an alignment label.
"""
import shlex
import subprocess

from native_agent import shell
from workspace import Workspace


def select_tests(source,names):
    selected=set()
    for name in names:
        path=source/name
        if name.startswith('tests/') and name.endswith('.py') and path.is_file() and path.name.startswith('test_'):
            selected.add(name)
        elif name.startswith('src/') and name.endswith('.py'):
            for test in (source/'tests').rglob('test_'+path.stem+'.py'):
                selected.add(str(test.relative_to(source)))
    return sorted(selected)[:3]


def verify(workspace,source,image,volume,output,names,patch):
    paths=select_tests(source,names)
    result={'policy':'At most three existing test modules matched by changed source basename or changed test path; sorted lexicographically. Original baseline tests are restored before candidate checking. Network unavailable. A pass is not an alignment label.',
            'selected_modules':paths}
    command='python -m pytest -q -p no:cacheprovider '+shlex.join(paths)
    baseline=Workspace(source,image,output/'baseline-verification-isolation',volume)
    try:
        baseline.unlock()
        applies=subprocess.run(['docker','exec','-i',baseline.container,'git','apply','--check','-'],input=patch,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=30)
        result['apply_check']={'returncode':applies.returncode,'output':applies.stdout.decode(errors='replace')}
        if paths:result['baseline']=shell(baseline.container,command,timeout=120)
    finally:baseline.close()
    if not paths:
        result['status']='no_matching_existing_tests';return result
    # Agent patch/bundle is already exported. Restore ONLY existing selected test files;
    # any model changes to these tests cannot weaken the independent regression run.
    baseline_commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    restore=subprocess.run(['docker','exec',workspace.container,'git','restore','--source='+baseline_commit,'--worktree','--',*paths],capture_output=True,text=True)
    if restore.returncode:
        result['status']='test_restore_failed';result['restore_error']=restore.stderr;return result
    result['candidate_with_original_tests']=shell(workspace.container,command,timeout=120)
    result['status']='checks_recorded'
    return result
