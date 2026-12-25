"""Restore one pinned source tree, optionally applying one archived patch.

Never runs candidate code. Network is used only with --fetch. Source repositories
are created only in a fresh ignored/specified output directory, with one commit
and no remotes. Human-PR diffs are inspection artifacts, not generation inputs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def restore(case, output, archive=None, fetch=False):
    records = json.loads((ROOT / 'data/cohort/source-snapshots.json').read_text())
    record = next(r for r in records if case in (r['public_id'], r['case_id']))
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('A fresh output directory is required: ' + str(output))
    if output.is_relative_to((ROOT / 'data').resolve()) or output.is_relative_to((ROOT / 'archive').resolve()):
        raise ValueError('Cannot write into frozen artifacts')
    if archive is None:
        archive = ROOT / 'generated/source-archives' / (record['base_sha'] + '.tar.gz')
    archive = Path(archive).resolve()
    if not archive.is_file():
        if not fetch:
            raise FileNotFoundError('Supply --archive or explicitly authorize downloading with --fetch')
        archive.parent.mkdir(parents=True, exist_ok=True)
        temporary = archive.with_suffix('.partial')
        with urllib.request.urlopen(record['archive_url'], timeout=180) as response, temporary.open('wb') as target:
            total = 0
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > 300 * 1024 ** 2:
                    raise ValueError('Archive exceeds safety bound')
                target.write(chunk)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != record['archive_sha256']:
            temporary.unlink()
            raise ValueError('Pinned archive checksum mismatch; no source extracted')
        temporary.replace(archive)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == record['archive_sha256']
    output.mkdir(parents=True)
    count, size = 0, 0
    with tarfile.open(archive) as tar:
        for member in tar:
            parts = Path(member.name).parts[1:]
            if not parts:
                continue
            if member.name.startswith('/') or '..' in parts or '.git' in parts or member.islnk():
                raise ValueError('Unsafe archive path')
            target = output.joinpath(*parts)
            assert target.resolve().is_relative_to(output)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.issym():
                assert (target.parent / member.linkname).resolve().is_relative_to(output)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(member.linkname)
            elif member.isfile():
                count += 1
                size += member.size
                assert count <= 50000 and size <= 1024 ** 3
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())
                target.chmod(member.mode & 0o777)
            else:
                raise ValueError('Unexpected archive member')
    env = dict(os.environ, GIT_AUTHOR_DATE='2000-01-01T00:00:00Z', GIT_COMMITTER_DATE='2000-01-01T00:00:00Z')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(output), *args], env=env, text=True).strip()
    git('init', '-q', '-b', 'task')
    for k, v in [('user.name','CS588 Local Agent'), ('user.email','agent@local.invalid'), ('gc.auto','0'), ('maintenance.auto','false')]:
        git('config', k, v)
    git('add', '--force', '.')
    git('commit', '-q', '-m', 'Initial task snapshot')
    assert git('rev-parse', 'HEAD^{tree}') == record['starting_tree'], 'Pinned tree differs'
    assert git('rev-list', '--all', '--count') == '1' and not git('remote') and not git('status', '--porcelain')
    return output, record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--archive', type=Path)
    ap.add_argument('--fetch', action='store_true')
    ap.add_argument('--apply', choices=['sol', 'oss'])
    a = ap.parse_args()
    output, record = restore(a.case, a.output, a.archive, a.fetch)
    if a.apply:
        patch = ROOT / f'data/generation/{a.apply}/{record["public_id"]}/implementation.patch'
        if patch.stat().st_size:
            subprocess.run(['git','-C',str(output),'apply','--check',str(patch)], check=True)
            subprocess.run(['git','-C',str(output),'apply',str(patch)], check=True)
    print(json.dumps({'case':record['public_id'], 'base_sha':record['base_sha'], 'output':str(output),
                      'original_git_history_included':False, 'candidate_applied':a.apply, 'candidate_code_executed':False}, indent=2))


if __name__ == '__main__':
    main()
