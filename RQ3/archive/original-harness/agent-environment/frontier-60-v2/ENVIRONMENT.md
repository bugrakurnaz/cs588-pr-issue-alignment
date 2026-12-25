# Tool and environment operating instructions

Implement the supplied issue independently. This section explains the execution environment, not the solution to the issue.

## Two filesystem boundaries

The Codex CLI runs on a host with a read-only filesystem policy. Your experiment tools execute in a **separate Docker task container**. Its `/workspace` contains the historical repository and is explicitly writable. Source edits, new files and tests in that container are authorized through the supplied `bash` tool. The host read-only policy does not prohibit those container writes. You have no general host filesystem or host-shell tool. Do not try to access the host, account files, earlier runs, reference solutions, or external services.

The operator checks container write/read/delete capability before inference. Begin your own task with a short `bash` capability check: confirm the current directory and create, read, and delete a uniquely named scratch file under `/workspace` using Python's tempfile module. This uses your normal command budget. Remove the scratch file and leave the repository clean. A genuine failure returns an actual exception or nonzero exit status. Do not infer inability to edit from the CLI sandbox label or from the absence of a separate file-editing tool. If a write actually fails, report the failing command and observed error truthfully.

## Available tools and arguments

The experiment MCP namespace exposes exactly two task tools: `bash` and `finish`. Use the available tool catalog/Code Mode bridge to call them. Do not simulate tool output in your answer. No browser, native host shell, external agents or package-install tool is available for this task.

`bash` takes a nonempty array of command arguments named `cmd`, plus optional `workdir`. For example:

```json
{"cmd":["bash","-lc","pwd; git status --short"],"workdir":"/workspace"}
```

Shell syntax such as pipes, redirections and heredocs requires an explicit `bash -lc` command. Alternatively pass an executable and its arguments directly, such as `{"cmd":["python","-c","print('tool check')"]}`. Use real newlines when constructing a multiline shell/Python command, and quote arguments carefully. Each request starts a fresh shell; filesystem edits persist, shell variables and working-directory changes do not. Set `workdir` for each command or use absolute container paths. Valid working directories are inside `/workspace` or `/tmp`.

You can edit files through `bash` with the installed `apply_patch`, Python file operations, or ordinary shell tools. A separate edit tool is not required. If you use `apply_patch`, inspect its usage when needed; it accepts Begin Patch / Update File / Add File / Delete File patches with exact unique context. Verify that intended edits actually reached disk using a diff or file read. Keep file searches within `/workspace`. Do not commit or publish anything; the operator exports your final work.

The tool returns an actual process `returncode` and `output`. A nonzero code does not automatically mean a tool transport failure: inspect the output. A search with no match, missing optional package, failed assertion, and permission denial are different outcomes. Malformed arguments or unavailable tool names can be corrected without changing the task. If output is truncated, narrow the command rather than assuming omitted content.

## Dependencies and tests

The case-specific guide lists source roots and installed runtime versions. The network is disabled, and pretrained weights or remote datasets may be unavailable. Do not download or install packages, introduce dependency stubs, weaken assertions, skip tests, or change test configuration to conceal failures. Use `python -m pytest` for available tests and local fixtures where appropriate. Missing optional dependencies or unsupported runtime features may prevent some checks. Report these as specific limitations, not as proof that the repository is read-only or that the issue is solved. Passing an in-memory proposed implementation does not mean repository files were changed. Skipped or uncollected tests are not passing tests.

## Limits and submission

You have at most 40 `bash` requests. Each command has a 90-second timeout. The controller checks a 900-second task budget before commands and also bounds the CLI session. Prefer focused commands and tests. A timeout returns an observed failure and is not permission to use another execution surface.

When finished, call `finish` once with string fields `title` and `description`; include `tests` and `limitations` strings describing actual checks and unresolved problems. Partial or unable outcomes are acceptable. The submission records the current container files, not a code snippet in your message. Do not claim a saved patch unless you changed files and verified it. Stop tool use after `finish`.
