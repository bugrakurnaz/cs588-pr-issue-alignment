"""Offline package smoke checks, with optional local pinned source restoration."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive',type=Path,help='Optional already-downloaded C026 source tar.gz; no download occurs')
    ap.add_argument('--output',type=Path,default=ROOT/'generated/smoke.json')
    a = ap.parse_args()
    results = []
    with tempfile.TemporaryDirectory(prefix='rq3-smoke-') as tmp:
        tmp = Path(tmp)
        def run(name,*args):
            p = subprocess.run([sys.executable,str(ROOT/'scripts'/name),*map(str,args)],cwd=tmp,text=True,capture_output=True)
            assert p.returncode == 0,p.stdout+'\n'+p.stderr
            results.append({'script':name,'status':'PASS'})
            return p.stdout
        run('reproduce.py','--output',tmp/'analysis')
        run('build_review_materials.py','--output',tmp/'review')
        assert len(list((tmp/'review').glob('C*.html'))) == 60
        for model in ['sol','oss']:
            plan = json.loads(run('rerun_generation.py','--case','C026','--model',model))
            assert plan['mode'].startswith('PLAN ONLY')
        plan = json.loads(run('rerun_judge.py','--packet','all'))
        assert len(plan['packets']) == 150 and plan['reference_labels_or_generator_identities_sent'] is False
        # Counterexample check for batch failure propagation. Execute the actual
        # wrapper child with clearly synthetic runtime/launcher/audit fixtures;
        # no candidate code, Docker or model is involved.
        tree = ast.parse((ROOT/'scripts/rerun_generation.py').read_text())
        child_program = next(n.value.value for n in ast.walk(tree) if isinstance(n,ast.Assign)
                             and any(isinstance(t,ast.Name) and t.id=='child' for t in n.targets)
                             and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str))
        for label,launcher_code,audit_errors,expected_success in [
            ('launcher_failure',7,[],False),('method_failure',0,['synthetic audit failure'],False),('success',0,[],True)]:
            fixture = tmp/('wrapper-'+label)
            campaign = fixture/'agent-environment/frontier-60-v2'
            campaign.mkdir(parents=True)
            (campaign/'runtime.py').write_text('''import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def start(cid):
 p=HERE/'results'/cid;p.mkdir(parents=True);(p/'state.json').write_text(json.dumps({'status':'prepared'}));return p
def finalize(out):
 (out/'synthetic-finalized.txt').write_text('finalized')
''')
            (campaign/'launch.py').write_text('raise SystemExit('+str(launcher_code)+')\n')
            (campaign/'audit.py').write_text('def audit(out):return '+repr({'errors':audit_errors})+'\n')
            response = subprocess.run([sys.executable,'-c',child_program,str(fixture),str(campaign),'synthetic-case'],capture_output=True,text=True)
            assert (response.returncode==0) == expected_success
            assert (campaign/'results/synthetic-case/synthetic-finalized.txt').is_file()
        results.append({'check':'synthetic wrapper counterexamples: launcher/audit errors propagate after finalization; success remains successful',
                        'status':'PASS','model_calls':0,'docker_containers_started':0})
        if a.archive:
            run('prepare_workspace.py','--case','C026','--output',tmp/'source','--archive',a.archive.resolve(),'--apply','sol')
            subprocess.run(['git','-C',str(tmp/'source'),'add','--all'],check=True,capture_output=True)
            names = subprocess.check_output(['git','-C',str(tmp/'source'),'diff','--cached','--name-only'],text=True).splitlines()
            saved = json.loads((ROOT/'data/generation/sol/C026/summary.json').read_text())['changed_files']
            assert sorted(names) == sorted(saved)
            for name in names:
                path = tmp/'source'/name
                if name.endswith('.py') and path.exists():
                    ast.parse(path.read_text(),filename=name)
            results.append({'check':'C026 pinned source tree restored and archived Sol patch applied; changed-file list and Python syntax match',
                            'status':'PASS','changed_files':len(names),'candidate_code_executed':False})
            from rerun_generation import stage, ORIGINAL_IMAGE
            for model in ['sol','oss']:
                args = SimpleNamespace(model=model,codex=Path('/bin/true'),ollama=Path('/bin/true'),node_repl=Path('/bin/true'),
                                       image=ORIGINAL_IMAGE,archive=a.archive.resolve())
                staged = tmp/('staged-'+model)
                envroot,cid = stage(args,staged,'C026')
                folder = envroot/('frontier-60-v2' if model=='sol' else 'oss-codex-60-v1')
                child = 'import os,sys;sys.path.insert(0,sys.argv[1]);os.environ["CS588_FRONTIER_OUT"]=sys.argv[2];import runtime,mcp_server;assert runtime.IMAGE==sys.argv[3]'
                checked = subprocess.run([sys.executable,'-c',child,str(folder),str(folder/'results'/cid),ORIGINAL_IMAGE],capture_output=True,text=True)
                assert checked.returncode == 0,checked.stdout+'\n'+checked.stderr
                results.append({'check':model+' execution-copy staging, pinned source restoration and runtime/gateway imports',
                                'status':'PASS','model_calls':0,'docker_containers_started':0})
    report = {'status':'PASS','checks':results,'source_restoration_tested':bool(a.archive),'model_calls':0,'docker_containers_started':0,'downloads':0}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
