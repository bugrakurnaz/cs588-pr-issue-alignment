#!/usr/bin/env python3
"""Small strict editor for Begin Patch / Add / Update / Delete patch blocks."""
from pathlib import Path
import sys


def apply(text):
    lines = text.splitlines()
    if not lines or lines[0] != '*** Begin Patch' or lines[-1] != '*** End Patch':
        raise ValueError('Expected *** Begin Patch and *** End Patch markers')
    index = 1
    changes = []
    while index < len(lines)-1:
        header = lines[index]
        index += 1
        operation = next((kind for kind in ['Add File', 'Update File', 'Delete File'] if header.startswith('*** '+kind+': ')), None)
        if operation is None:
            raise ValueError('Unexpected patch header: '+header)
        path = Path(header.split(': ',1)[1])
        resolved = path.resolve()
        try:
            resolved.relative_to(Path.cwd().resolve())
        except ValueError:
            raise ValueError('Patch path must remain inside the workspace')
        block = []
        while index < len(lines)-1 and not lines[index].startswith(('*** Add File:', '*** Update File:', '*** Delete File:')):
            block.append(lines[index])
            index += 1
        if operation == 'Delete File':
            if block:
                raise ValueError('Unexpected delete body')
            changes.append((path, None))
        elif operation == 'Add File':
            if path.exists() or not all(line.startswith('+') for line in block):
                raise ValueError('Add File requires a new path and + prefixed lines')
            changes.append((path, '\n'.join(line[1:] for line in block)+'\n'))
        else:
            original = path.read_text().splitlines()
            cursor = 0
            hunks = []
            for line in block:
                if line.startswith('@@'):
                    hunks.append([])
                elif line == '*** End of File':
                    continue
                else:
                    if not hunks:
                        hunks.append([])
                    hunks[-1].append(line)
            for hunk in hunks:
                if not hunk:
                    continue
                if any(line and line[0] not in ' +-' for line in hunk):
                    raise ValueError('Hunk lines require a context, + or - prefix')
                old = [line[1:] if line else '' for line in hunk if not line.startswith('+')]
                new = [line[1:] if line else '' for line in hunk if not line.startswith('-')]
                positions = [i for i in range(cursor, len(original)-len(old)+1) if original[i:i+len(old)] == old]
                if not old or len(positions) != 1:
                    raise ValueError(f'Context must match exactly once: {path}')
                pos = positions[0]
                original[pos:pos+len(old)] = new
                cursor = pos+len(new)
            changes.append((path, '\n'.join(original)+'\n'))
    # Validate all hunks before writing anything.
    for path, content in changes:
        if content is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        print('Patched', path)


if __name__ == '__main__':
    try:
        apply(sys.argv[1] if len(sys.argv)>1 else sys.stdin.read())
    except Exception as error:
        print(f'apply_patch: {error}', file=sys.stderr)
        raise SystemExit(1)
