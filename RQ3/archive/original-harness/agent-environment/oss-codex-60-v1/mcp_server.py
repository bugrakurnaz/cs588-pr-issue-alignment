"""Bind the validated offline gateway to exactly one operator-selected case."""
import importlib.util
import os
from pathlib import Path
import json
import time

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("clean_gateway", HERE.parent / "frontier-clean-20261127/mcp_server.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
core.OUT = Path(os.environ["CS588_FRONTIER_OUT"]).resolve()
assert core.OUT.parent == HERE / "results"
core.SCHEMAS[0]['description'] = ('Run a command in the writable OFFLINE Docker task container, not on the read-only host. '
    'Arguments: cmd is an array of executable/argument strings; use ["bash","-lc", "..."] for shell syntax. '
    'Optional workdir is /workspace or /tmp or their descendants. Files persist between calls; shell state does not. '
    'Source and test file edits in /workspace through this tool are authorized. Returns actual returncode/output. '
    'Use this tool for reading, editing and testing; no separate editing tool is required.')
original_call = core.call


def call(name, args):
    if name not in ['bash', 'finish']:
        return original_call(name, args)
    before = json.loads((core.OUT / 'state.json').read_text())['commands']
    try:
        result = original_call(name, args)
    except Exception as error:
        result = {'error': str(error)}
    after = json.loads((core.OUT / 'state.json').read_text())['commands']
    with (core.OUT / 'gateway-requests.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(at=time.time(), tool=name, arguments=args, result=result,
                                    command_executed=after > before)) + '\n')
    return result


core.call = call
if __name__ == "__main__":
    core.main()
