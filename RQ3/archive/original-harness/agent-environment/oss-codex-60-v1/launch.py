"""Reuse the validated clean CLI launcher with a per-case output/server binding."""
import importlib.util
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("clean_launch", HERE.parent / "frontier-clean-20261127/launch.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
core.HERE = HERE
core.OUT = Path(os.environ["CS588_FRONTIER_OUT"]).resolve()
assert core.OUT.parent == HERE / "results"
core.CLI = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
original_environment = core.environment


def environment():
    env = original_environment()
    env["CS588_FRONTIER_OUT"] = str(core.OUT)
    return env


core.environment = environment
original_options = core.options


def options(cwd):
    args, values = original_options(cwd)
    # CLI MCP processes inherit an allowlist, not arbitrary parent variables.
    values['mcp_servers.experiment.env'] = {'CS588_FRONTIER_OUT': str(core.OUT)}
    args += ['-c', 'mcp_servers.experiment.env.CS588_FRONTIER_OUT=' + core.json.dumps(str(core.OUT))]
    values['developer_instructions'] = (HERE / 'ENVIRONMENT.md').read_text()
    args += ['-c', 'developer_instructions=' + core.json.dumps(values['developer_instructions'])]
    return args, values


core.options = options
original_preflight = core.preflight


def preflight(cwd):
    args, values = original_preflight(cwd)
    # Verify that the enriched environment text reached developer context, not just a saved file.
    result = core.subprocess.run([core.CLI, *args, '-c', 'mcp_servers.node_repl.enabled=false',
        'debug', 'prompt-input', (core.OUT / 'issue.json').read_text()], cwd=cwd,
        env=environment(), capture_output=True, text=True, timeout=45)
    if result.returncode:
        raise RuntimeError('Environment guidance context check failed')
    messages = core.json.loads(result.stdout)
    expected = (HERE / 'ENVIRONMENT.md').read_text()
    present = any(m.get('role') == 'developer' and expected in '\n'.join(
        c.get('text', '') for c in m.get('content', [])) for m in messages)
    (core.OUT / 'environment-guidance-preflight.json').write_text(core.json.dumps(
        dict(no_inference=True, exact_environment_text_in_developer_context=present,
             environment_sha256=core.hashlib.sha256(expected.encode()).hexdigest()), indent=2) + '\n')
    if not present:
        raise RuntimeError('Environment guidance missing from developer context')
    return args, values


core.preflight = preflight
# Backend-specific transport overrides; all frontier tool/context controls remain.
frontier_environment = core.environment
frontier_options = core.options

def local_environment():
    env = frontier_environment()
    env['CODEX_HOME'] = str(HERE / '.runtime')
    return env

def local_options(cwd):
    args, values = frontier_options(cwd)
    for key in ['openai_base_url', 'model_catalog_json']:
        values.pop(key, None)
    values.update({'model_catalog_json': str(HERE / 'model-catalog.json'),
        'mcp_servers.node_repl.command': '/Applications/ChatGPT.app/Contents/Resources/cua_node/bin/node_repl',
        'mcp_servers.node_repl.args': [], 'mcp_servers.node_repl.startup_timeout_sec': 120,
        'model': 'gpt-oss:20b', 'model_provider': 'cs588_local_ollama',
        'model_providers.cs588_local_ollama': {'name': 'CS588 local Ollama',
            'base_url': 'http://127.0.0.1:11436/v1', 'wire_api': 'responses',
            'requires_openai_auth': False, 'request_max_retries': 0, 'stream_max_retries': 0,
            'stream_idle_timeout_ms': 180000},
        'model_context_window': 65536, 'model_auto_compact_token_limit': 57344})
    flags = args[:args.index('-c')]
    args = flags[:]
    def flatten(prefix, value):
        if isinstance(value, dict):
            for child, item in value.items():
                yield from flatten(prefix + '.' + child, item)
        else:
            yield prefix, value
    for name, item in values.items():
        for key, value in flatten(name, item):
            args += ['-c', key + '=' + core.json.dumps(value, separators=(',', ':'))]
    return args, values

core.environment = local_environment
core.options = local_options

if __name__ == "__main__":
    if sys.argv[1] not in ["preflight", "run"]:
        raise ValueError("No automatic resumption or performance retries")
    core.main(sys.argv[1])
