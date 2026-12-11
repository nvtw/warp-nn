# Local coding agent

`examples/coding_agent.py` runs Qwen or Muse using the shared chat loop, model
sampling defaults and decoding runtime. It can search a repository, edit files,
run tests, inspect failures and try again. The default budget is 64 tool rounds
per request, with a 32,768-token context; both are configurable.

## Start from a repository

```bash
.venv/bin/python examples/coding_agent.py /path/to/Qwen3.8-27B-GGUF \
  --trusted-folder /path/to/repository --reasoning-effort medium \
  --prompt 'Inspect this project, run its tests, fix the failing tests and validate the changes.'

.venv/bin/python examples/coding_agent.py /path/to/Muse-Glimmer-30B-GGUF \
  --trusted-folder /path/to/repository
```

The example creates a **disposable copy** and prints its session directory in the
Warp-NN application state directory. It retains the workspace, an unchanged baseline,
command logs, progress checkpoints and review files. It does not apply changes to
the source repository. On normal exit, inspect `changes.txt`, `changes.patch` and
the edited files in `workspace/`. Review changes before applying selected hunks
or copying files back. Patches describe text changes; binary/large files and empty
file creation may require manual review. The source may have changed since the
copy was made, so check a patch before applying it.

Git metadata, `.agents`, `.codex`, `.env`/`.env.*`, `.ssh`, `.aws`, common dependency
and cache directories are excluded. Symlinks and special files are omitted;
regular hard-linked files are copied into independent files. This is not a secret
scanner: everything else copied from the selected repository is available to the
model. Add exclusions for private files, generated assets or large directories:

```bash
--workspace-exclude 'data/*' --workspace-exclude '*.safetensors'
```

Resume the retained workspace and its progress checkpoint:

```bash
.venv/bin/python examples/coding_agent.py /path/to/model \
  --cwd /path/to/repository -c -p 'Continue the remaining work.'
```

Use `-r` to choose a retained workspace or `--resume-workspace DIRECTORY` to
open it by path. Startup resumes the most recent terminal conversation in that
workspace. Within the terminal, `/new` starts a fresh conversation, `/resume`
selects a prior conversation in the same workspace, `/session` shows the
workspace and model, and `/diff` writes a review. Tab completes slash commands
where Python provides readline. The agent loads the repository's original
`AGENTS.md` at startup if present.

While the agent works, type a direction and press Enter. The terminal echoes
the line when it queues it. On desktop, the composer stays available. Steering
waits for the current model response or tool call to reach a boundary, skips
unstarted tool calls, and starts the next response with your direction.
Alt+Enter queues a follow-up that waits for the turn to finish. In the terminal,
`/queue TEXT` also queues a follow-up. Escape cancels the active turn and clears
queued messages. A background job that already returned its job ID can be
inspected or cancelled through the job tools.

`/session` shows the most recent prompt's context usage. Use `/compact` to archive
and shorten the active context, or `/file PATH [QUESTION]` to include a
bounded excerpt through the workspace file tools.

Command logs and completed job status survive restart. The harness records
interrupted tool calls without replaying them. One session cannot be opened by two
agents simultaneously. Regenerate the review files after an interrupted run:

```bash
.venv/bin/python -m warp_nn.runtime.services.workspace_session /tmp/warp-nn-agent-SESSION
```

New session directories are retained under the application state directory until
you delete them. Old temporary sessions still open by explicit path.

## Desktop coding

Open **Qwen4 Desktop Coding Agent** from `launchers/` or run
`python examples/qwen_gui.py /path/to/model --trusted-folder /path/to/repository`.
On Windows the desktop coding launcher runs the sandbox in WSL and opens a
browser window. Native Windows and Linux can both run Desktop Chat.

Desktop coding uses the same workspace lock, tools, command logs, and review
files as the terminal. Use **Review changes** to get the patch path and **Stop**
or Escape to interrupt a turn. Desktop conversations are saved in the browser
under their workspace. To reopen the desktop conversation, use the same browser
profile and server port with `--resume-workspace DIRECTORY`.

## Tools and longer tasks

The core tools are `read_file`, `run_command`, `edit_file` and `write_file`.
Use file tools to explore, exact edits for targeted changes, and Bash for checks.

- `list_files` and `search_files` return deterministic pages with explicit next
  offsets. Search supports literal strings, regex (with an installed ripgrep),
  filename globs and up to five surrounding lines. Offsets count output records;
  restart pagination if files change between requests.
- With Qwen4 and `--multimodal`, `open_image` attaches a PNG to the tool result
  so the model can inspect it. Use a workspace-relative path or an absolute path
  in an approved folder.
- On a desktop with Zenity, `request_directory` asks for session-only, read-only
  access to a specific external folder. Approval lets the file and image tools
  read from the original location.
- `read_file` returns numbered lines, a SHA256 and a continuation marker. Text
  tools accept files up to 4 MiB; use a bounded command for larger data.
- `write_file` atomically replaces a file. `edit_file` applies one exact replacement
  or several replacements together. Every match must be unique in the original
  file and edits in one batch must be disjoint.
  An optional `expected_sha256` rejects stale edits. This is per-file atomicity,
  not a multi-file transaction.
- `run_command` returns quickly with a job ID for longer commands. Use
  `poll_command`, `read_command_log` (offset or tail), and `cancel_command`.
  Only one command runs at a time; edits wait for it to finish. Bash runs without
  startup files and with `pipefail`, so piping test output does not hide failure.
- `set_executable` safely replaces a compiled artifact with an executable copy.
  Some linkers produce a non-executable output because unrestricted `chmod` is
  blocked. This tool supports regular artifacts up to 256 MiB.
- `save_progress` records the model's task, constraints, discoveries, tests and
  next steps. When the prompt approaches its context limit, the terminal and
  desktop keep room for the next answer. They retain user text, the checkpoint,
  recent tool exchanges, and current attachments in the active context. Large
  results and older attachments stay in the saved history. The terminal prints
  the archive path, and desktop keeps the original transcript in the sidebar.
  If the retained prompt still exceeds the limit, reduce the current input or
  use a larger context window.

Displayed command output is limited to 48 KiB, but the command continues and up
to 16 MiB is retained in its log. Further output is drained and discarded. Read
logs instead of piping commands to `head` or `tail`. Jobs have a default five-minute
wall timeout, adjustable up to one hour. Escape cancels generation and commands
started in that turn; session exit cancels remaining jobs and their descendants.

For projects requiring an existing dependency installation, expose it explicitly
as read-only and invoke its interpreter by absolute path:

```bash
--sandbox-read-only /path/to/preinstalled/venv
```

Additional directories may be needed for interpreter symlink targets. The flag is
repeatable. Dependency installation, network services, GPU access and host GUI
windows are not supported inside the sandbox. Use headless tests for GUI logic.
For example, ask for `minesweeper.py` with a tkinter GUI and a `--self-test` mode,
then have the model compile it and run its self-tests.

## Containment and resource budgets

### Choose direct account access

By default both clients work in a sandboxed copy. To edit the original project,
launch the terminal or desktop coding client with an explicit folder and
`--unsafe-shell`:

```bash
python examples/coding_agent.py /path/to/model --cwd /path/to/repo --unsafe-shell
python examples/qwen_gui.py /path/to/model --trusted-folder /path/to/repo --unsafe-shell
```

The launcher displays the resolved folder and asks you to type `allow` before it
loads the model. For unattended use, pass `--confirm-direct-access` as an explicit
acknowledgment. This mode edits the original files and runs shell commands with
your account's environment and permissions. A command can reach files outside
the selected folder, use inherited credentials, and use the network. Choose it
only for projects and tasks you trust. Linux or WSL with Bash is required.

### Sandboxed copy

Sandboxed file tools, search subprocesses and shell commands use the same isolated
worker boundary. It requires Linux x86-64/AArch64, Landlock ABI 6+, libseccomp and
Bash. Missing support or setup failure never falls back to uncontained execution.
The ordinary chat's `--tools` mode also copies the workspace by default.
Direct library callers must supply a dedicated directory; `shell="none"` is an
explicit file-only mode, not a kernel sandbox.

Landlock restricts file contents to the workspace, the system/Python runtime,
and any explicitly supplied read-only dependency paths. Writes are confined to
the workspace. Seccomp uses a default-deny syscall policy: network sockets, host
display access, metadata mutations, process escape mechanisms and cross-process
control are blocked. The launcher clears the inherited environment and file
descriptors, disables Python site startup, and snapshots its trusted source before
exposing the workspace. File tools use directory descriptors with no symlink
following, bounded regular-file reads and atomic replacement. External hard-link
aliases cause command preflight to refuse the workspace. Original repository
control files are protected by exclusion and by never automatically applying edits.

Default resource controls:

| Resource | Default | Enforcement |
|---|---:|---|
| Job resident memory | 8 GiB | Process-group monitoring, approximately every 250 ms |
| Workspace logical size | 2 GiB | Preflight and approximately one-second monitoring |
| Tasks in a command job | 64 | Group monitoring plus a per-UID kernel process limit |
| Individual file | 256 MiB | Kernel file-size limit |
| Per-process address space | Twice the job memory budget | Kernel limit |
| Log retention | 16 MiB/job, 64 new jobs/session | Parent-side bounds |

Adjust `--sandbox-memory-gib` and `--sandbox-workspace-gib` for larger builds.
Library users can configure `SandboxLimits` directly. Repository copies also have
a total-size budget and reject individual files over 256 MiB; exclude large assets
and expose necessary existing assets read-only instead.

This is practical local containment, not a VM or a multi-tenant execution service.
It shares the host kernel. Monitoring is **best effort**, not a strict cgroup or
filesystem quota: bursts can overshoot, resource scans have overhead, and logical
file size does not account for every filesystem allocation. Filesystem metadata
is not completely hidden. The custom syscall allowlist can reject legitimate
build-tool operations. Code produced by the model is still untrusted when you
choose to run it outside the sandbox. These limits are deliberate; broadening the
syscall policy is not the default response to a failed build.

See the [Linux Landlock documentation](https://docs.kernel.org/userspace-api/landlock.html)
and [seccomp documentation](https://docs.kernel.org/userspace-api/seccomp_filter.html)
for the underlying mechanisms.

## Model settings and implementation

Add `--dflash-path /path/to/assistant` for speculative decoding. Qwen also supports
`--mtp`, `--reasoning-effort medium` and `--no-thinking`. Tokenizer-selected sampling
remains unchanged:

| Model / mode | Temperature | Top-p | Top-k | Presence penalty |
|---|---:|---:|---:|---:|
| Qwen, thinking | 1.0 | 0.95 | 20 | 0.0 |
| Qwen, non-thinking | 0.7 | 0.8 | 20 | 1.5 |
| Muse | 1.0 | 0.95 | 64 | 0.0 |

These follow the [Qwen](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices)
and [Muse](https://huggingface.co/meta-models/Muse-Glimmer-30B) model cards.
Settings are printed at startup and can be overridden.

The changes live in `runtime/services`: `sandbox.py` handles process containment,
`workspace_files.py` implements isolated file operations, `coding_tools.py` exposes
tools and jobs, `workspace_session.py` manages copies/review, and `agent_context.py`
compacts conversation history. The shared chat loop integrates them. Model kernels,
sampling and speculative decoding do not depend on these services.

## Validation

Regression tests exercise hard-link and directory-swap protection, protected paths,
FIFO rejection, stale hashes and atomic edits, search pagination, process cleanup,
output retention, pipeline failure status, resource budgets, read-only dependencies,
C compilation/execution, session locking/resumption, and context compaction.

Local full-checkpoint smoke tests repaired a failing Python unit test with Qwen
medium thinking and Muse non-thinking. A Qwen non-thinking run with an 8,192-token
context exercises compaction after a large read. These are workflow checks, not a
model reliability benchmark: one Muse thinking attempt hit the repetition guard.
A synthetic 10,000-file repository took about 0.45 seconds to copy, and about
0.1 seconds to fetch its last search/list page on the development machine.
