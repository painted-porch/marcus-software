# marcus-software

The software-building extension for [Marcus](https://github.com/painted-porch/marcus).

## What this is

Marcus is an open-source coordinator in which independent AI agents pull tasks from a shared task board instead of being told what to do by a central scheduler.
It is being split in two.
The **kernel** is the part every project needs: the board, the rule that one agent holds a task at a time, the time limit on that hold, and the rules for what counts as done.
An **extension** is a separate program, in its own repository, that uses the kernel for one kind of work.

This repository is the extension for building software.
It is where everything Marcus knows about software is moving: turning "build me a todo app" into a board of tasks, the duties of an agent that writes code, and the checks that say the code works.
Today that knowledge is tangled through the kernel's source code.
It moves here one small step at a time, and the kernel ends up knowing nothing about software.

## Status

The repository was created on 2026-12-11.
It holds the frame the moved code has to fit (one module that talks to the kernel, a test that fails if anything else does, and CI that runs both against a released kernel) and the first code to arrive from the kernel, the reader of Claude Code's session logs.

| Here now | File |
| --- | --- |
| The one door to Marcus | `marcus_software/kernel.py` |
| The guard that keeps it the only door | `tests/unit/test_kernel_surface.py` |
| The door's own tests, with a scripted stand-in | `tests/unit/test_kernel.py` |
| The door against a real kernel server, model off | `tests/integration/test_door_against_a_real_kernel.py` |
| The reader of a Claude Code session log, and the parsers it uses | `marcus_software/transcript_reader.py`, `marcus_software/worker_intent.py` |

What arrives, in the order the kernel's plan gives it:

| Arrives | From the kernel's | Kernel issue |
| --- | --- | --- |
| A verifier agent that claims "verify" tasks and checks the work | new here | [#964](https://github.com/painted-porch/marcus/issues/964) |
| The checks a verifier runs, and landing passing work | `src/ai/validation/`, the git code in `src/marcus_mcp/tools/task.py` | [#928](https://github.com/painted-porch/marcus/issues/928), [#929](https://github.com/painted-porch/marcus/issues/929), [#930](https://github.com/painted-porch/marcus/issues/930) |
| The decomposer, which turns a description into tasks | `src/marcus_mcp/tools/nlp.py` and what it calls | [#932](https://github.com/painted-porch/marcus/issues/932) |
| One install that provides all of it | this repository | [#935](https://github.com/painted-porch/marcus/issues/935) |

The whole plan is `docs/program/MODULARIZATION-PLAN.md` in the kernel repository.

### The reader of Claude Code's session logs

Each worker in a software-building run is a session of the Claude Code command-line tool, which writes a log of every model call it makes.
`marcus_software/transcript_reader.py` reads such a log and returns each call as a record in the shape the kernel's `report_cost` tool takes (kernel contract 2.5.0), with the agent and the card it belongs to beside it.
It came from the kernel's `src/cost_tracking/worker_ingester.py` (kernel issue [#958](https://github.com/painted-porch/marcus/issues/958)), where it wrote each call into the kernel's cost ledger itself; here it imports nothing from Marcus and writes nothing.

**Nothing calls it.**
Since kernel issue [#1120](https://github.com/painted-porch/marcus/issues/1120) the launcher reports each session's totals when the session ends, from the result Claude Code prints, so nothing needs these logs to be read.
The reader is kept for sessions a launcher cannot report, such as one killed before it exits; a tool that sends its records to Marcus is added only when a real run shows such a gap.
Claude Code's documentation says this log format is internal and can change in any release.

Worked example, from the logs of a real run on 2026-12-19 (three workers, six sessions): the reader returns 39 calls and 2,119,048 tokens, the same 39 calls, token for token and card for card, that the kernel's reader wrote to a ledger from the same logs.

## The one rule: one door

An extension reaches the kernel the way any other client does: over MCP (Model Context Protocol, the wire protocol agents use to call the server's tools), through the [`marcus-toolkit`](https://github.com/painted-porch/marcus-toolkit) client, against a released kernel.
It never imports kernel code.

In this repository that rule is one module and one test.

- `marcus_software/kernel.py` is the only module that imports anything from Marcus.
  It takes exactly two names from the toolkit: `MarcusMCPClient` and `MarcusClientError`.
- `tests/unit/test_kernel_surface.py` fails if any other module imports the toolkit, if any file in the package or its tests imports the kernel's own packages (`src`, `marcus_mcp`), or if `kernel.py` takes a name that is not on the declared list.

Worked example: a module moved here from the kernel still contains `from src.core.models import Task`.
The guard fails and names the file and the import, on the pull request that moved it.
The fix is to carry what the module needs in a tool's reply, not to import it.

A later step that needs more of the toolkit adds the name to the guard's declared list in the same pull request that starts using it, so the list is always the whole dependency.

The door itself is two things:

```python
from marcus_software.kernel import open_board

board = open_board("http://127.0.0.1:4298/mcp")   # one MCP handshake
reply = board.call("ping", {"echo": "hello"})     # one tool call, sent once
```

A call is sent once and never repeated by the door, because the kernel may already have acted on a call whose reply was lost.
Every failure reaches the caller as `MarcusClientError`.

## Kernel release

This repository runs against Marcus kernel release **`v0.4.2`** (kernel contract 2.2.4).
CI states it as `MARCUS_REF` in `.github/workflows/ci.yml`, checks that release out, starts a server from it and opens the door against it on every pull request.
Move it on purpose, in its own pull request, with the door check passing.

## Install and check

Python 3.11 or later.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"

.venv/bin/ruff check .
.venv/bin/black --check .
.venv/bin/mypy marcus_software
.venv/bin/pytest -m unit
```

The environment must not be able to import kernel code, or the tests would not prove the extension stands alone.
`python -c "import src"` should fail in it.

## The door against a real kernel

This starts a private Marcus server with its language model off and every provider key removed, and costs nothing.
It needs a kernel checkout at the pinned release and a second interpreter that has the kernel's dependencies.

```bash
git clone --branch v0.4.2 https://github.com/painted-porch/marcus.git ../marcus-v0.4.2
python -m venv ../kernel-env && ../kernel-env/bin/pip install -e ../marcus-v0.4.2

MARCUS_CHECKOUT=../marcus-v0.4.2 \
MARCUS_KERNEL_PYTHON=../kernel-env/bin/python \
.venv/bin/pytest -m integration
```

Expected: 3 passed.
Without the two variables the tests are skipped on your machine and fail in CI, where a skipped live check would look like a passed one.

## Glossary

| Term | Meaning |
| --- | --- |
| Kernel | the part of Marcus every project needs: the board, task claiming, time-limited claims, the rules for done, and the server agents talk to |
| Extension | a program in its own repository that uses the kernel for one kind of work; the kernel never calls into it |
| Board | the shared list of tasks agents pull from |
| MCP | Model Context Protocol, the wire protocol agents and extensions use to call the kernel's tools |
| Tool | one named operation the kernel's server offers over MCP, such as `request_next_task` |
| `marcus-toolkit` | the client library every extension uses instead of importing kernel code |
| Kernel contract | the versioned list of tools and replies an extension may rely on: `docs/architecture/kernel-contract.md` in the kernel repository |
| The door | `marcus_software/kernel.py`, the one module that talks to the kernel |
| Kernel-door guard | `tests/unit/test_kernel_surface.py`, the test that keeps the door the only one |
| Decomposer | the code that turns a prose description into a graph of board tasks |
| Verifier | an agent that claims "verify" tasks, checks work it did not write, and reports a verdict |

## Related

- Kernel: [painted-porch/marcus](https://github.com/painted-porch/marcus); the split is decided in `docs/architecture/adr/0013-kernel-and-extensions.md` there.
- This repository's first step: [painted-porch/marcus#957](https://github.com/painted-porch/marcus/issues/957), part of [#935](https://github.com/painted-porch/marcus/issues/935) and epic [#924](https://github.com/painted-porch/marcus/issues/924).
- How to build an extension: `docs/architecture/building-an-extension.md` in the kernel repository.
- Another extension built the same way: [painted-porch/citation-verifier](https://github.com/painted-porch/citation-verifier).
