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
It holds the frame the moved code has to fit (one module that talks to the kernel, a test that fails if anything else does, and CI that runs both against a released kernel), the first code to arrive from the kernel, the reader of Claude Code's session logs, a verifier agent that passes good work, and the planner, which turns a description into cards.

| Here now | File |
| --- | --- |
| The one door to Marcus | `marcus_software/kernel.py` |
| The guard that keeps it the only door | `tests/unit/test_kernel_surface.py` |
| The door's own tests, with a scripted stand-in | `tests/unit/test_kernel.py` |
| The door against a real kernel server, model off | `tests/integration/test_door_against_a_real_kernel.py` |
| The reader of a Claude Code session log, and the parsers it uses | `marcus_software/transcript_reader.py`, `marcus_software/worker_intent.py` |
| The verifier, which claims "verify" and "verify-product" cards, passes good work and sends failed work back | `marcus_software/verifier.py` |
| Starting the finished product | `marcus_software/product.py` |
| The landing, which puts checked work on `main` | `marcus_software/landing.py` |
| The review of a builder's code: it runs the tests that go with the card's files, and asks a model, through Claude Code, whether the code does what the card asks for. The verifier uses it when started with `--review` | `marcus_software/review.py`, `marcus_software/validation/` |
| Running one shell command to its end, for the verifier and the review | `marcus_software/commands.py` |
| The planner, which turns a description into cards on a board | `marcus_software/planner/` |

What arrives, in the order the kernel's plan gives it:

| Arrives | From the kernel's | Kernel issue |
| --- | --- | --- |
| The checks a verifier runs, and landing passing work | `src/ai/validation/`, the git code in `src/marcus_mcp/tools/task.py` | [#928](https://github.com/painted-porch/marcus/issues/928), [#929](https://github.com/painted-porch/marcus/issues/929), [#930](https://github.com/painted-porch/marcus/issues/930) |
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

### The planner

The planner turns a sentence or a page about a product into the cards that agents build it from.
It came out of the Marcus server (kernel issue [#992](https://github.com/painted-porch/marcus/issues/992)) and is a client like any other now.
**It needs a kernel of contract 5.0.0 or later, which no release has yet.**
It asks the server which one it has before it asks a model, and stops when that is too old.

Make a project:

```bash
python -m marcus_software.planner --url http://localhost:4298/mcp \
    --name todo --project-root ~/projects/todo "Build a to-do app"
```

Add work to it later, which leaves the cards and files that are there as they are:

```bash
python -m marcus_software.planner --url http://localhost:4298/mcp \
    --add-to <project id> --project-root ~/projects/todo "Add a search page"
```

**It asks a language model, and that costs money.**
It reads which one, and the key, from the `ai` section of Marcus's `config_marcus.json`: the one named with `--config` or `MARCUS_CONFIG`, or the one in the current folder.
The key can also come from `CLAUDE_API_KEY` or `OPENAI_API_KEY`.

| Argument | Meaning |
| --- | --- |
| `"..."` or `@FILE` | the description, or a file that holds it |
| `--project-root` | the project's folder, which the server must be able to reach too |
| `--options` | the options of the kernel's `create_project`, as JSON or `@FILE`: `complexity` (`prototype`, `standard`, `enterprise`), `decomposer` (`feature_based`, `contract_first`), `verification_cards` and the rest |

In order, it

1. asks the model what the product must do, and what its users must be able to do;
2. writes the designs into `docs/` and, for a new project, the first files. It adds files and replaces none that is there (a second design of one name gets a number), writes nothing outside the folder, and commits only what it wrote;
3. sends Marcus the whole list of cards in one call, so agents never see half a plan;
4. files each design on its card, with a sentence on how to use it, and reports what the model cost.

The answer is JSON on standard output: Marcus's reply, with `planned` for what the planner knows and `warnings` for what could not be filed.
With `contract_first` the design is divided into domains, and each has one card, because two builders would write the same files.
`planned.cards` says how many cards the model wrote, which of them are a part of another card now, and how many were sent to the board.
The exit status is 0 when the cards are on the board, 1 when they are not (the answer then says why, and what the model cost), and 2 when the call was wrong.

| File in `marcus_software/planner/` | What it does |
| --- | --- |
| `__main__.py` | the command |
| `on_the_board.py` | talks to Marcus, and is the only file there that does |
| `nlp_tools.py` | the stages in order; `plan()` returns the cards, the designs and the files |
| `advanced_parser.py` | the questions about features, and the cards made of the answers |
| `one_card_per_domain.py` | joins the cards of one domain, and keeps what each asks for |
| `outcome_coverage.py`, `spec_coverage.py` | is there a card for all that was asked? |
| `folder.py` | writes the first files into the project's folder, and commits them |
| `providers/` | the language models it can ask |

It is a copy, and was compared with the kernel's own on the same model answers: 12 new projects, with both ways of planning, three sizes, with and without check cards, and 2 additions to a project.
The questions, cards, files, designs and costs were the same, but for two things.
A card added to a project without check cards has the type `task` instead of `implement`, and a warning about such projects counts the README's card too.

### The verifier

In a software-building run, a builder closes an `implement` card on its own evidence, and a `verify` card that depends on it carries the verdict.
The kernel never offers that `verify` card to the builder or the builder's vendor; `marcus_software/verifier.py` is the agent that takes it.

It reads what to check from the `verify` card's `inputs`:

| Input | Written by | What it is |
| --- | --- | --- |
| `verification_commands` | whoever set up the board | the commands to run, in order; never the builder's choice. An empty list means there is nothing to run: the verifier checks only that the card has a new commit, and lands it |
| `commit`, or `branch` | the builder, through the kernel's handoff of its evidence | the work to check |
| `start_command`, `readiness_probe`, `verifications` | the builder of an `integration` card, the same way | how the finished product is started; read on a `verify-product` card only (below) |
| `baseline_commit.<implement card>` | the kernel, on contracts 2.8.0 to 2.14.0 | the commit the builder's claim started from; used only when the launcher recorded no start (below) |
| `implement_card`, or the key for the card's type (below) | whoever set up the board | the id of the card it checks, so failed work can be sent back and that card's baseline is the one used; without it, the card named by the one baseline key |

The kernel's handoff is cumulative: a closing card's own inputs ride on to the cards after it.
So on a chain (B after A), B's check carries A's baseline as well as B's, and a product check carries the `implement_card` of the verify card before its integration card.
The verifier therefore reads the name its card's type says, and uses only that card's baseline; a card with two baselines and no name is declined.

The kernel's handoff never overwrites a key the `verify` card already holds, so a builder cannot replace the commands that check its work.
That holds only when the board's setup writes `verification_commands` on the `verify` card: if setup leaves them out, a builder's evidence carrying that key would fill it in through the handoff. The decomposer that sets up software boards ([#966](https://github.com/painted-porch/marcus/issues/966)) must always write them.
The verifier checks the builder's commit out in a fresh, detached git worktree, so no builder's checkout is touched, and runs each command there.

A builder may report a commit hash that does not exist, because git showed it the first seven characters and it made up the rest.
The verifier then checks the one commit its branch has gained since the card started whose hash starts with the same seven, and records what was reported as `reported` in its evidence.
When there is no such commit, or more than one, the card is sent back, and the reason names the branch and its last commit, so the next builder can find the work.

The verifier first works out where the card's work starts, its **baseline**:

1. the launcher's record: before each card, the session script names the commit the session is on, `refs/marcus/start/<branch>/<chore>`, and the verifier takes the latest one the builder's commit descends from;
2. without one, the kernel's `baseline_commit.<card>`, on a kernel that sends it;
3. without either, the last commit the work shares with `main`. Work committed on `main` itself then has no known start.

The builder does not say where it started: that decides which work counts as its own.

It then refuses a commit that does not descend from the baseline, or that holds no work of the builder's own.
Work already on `main` that the builder only took in is not its own; a merge counts only when its result is not the one git makes alone.
The kernel closes a card without looking at git (from contract 2.14.0), so this is where a builder that committed nothing is caught.
The reason names `refs/marcus/leftover/`, where the launcher keeps files a session left uncommitted.
When every command exits 0 it puts the work on `main` (below), then closes the card with `{"verdict": "passed", "checks": [...], "commit": ..., "baseline": ..., "landing": ...}`; each check records the command, its exit code, its time and the end of its output.
It makes no model calls unless it is started with `--review` (below).

It takes four kinds of check card, one for each kind of card a builder works on:

| Check card | Checks | Names it in |
| --- | --- | --- |
| `verify` | `implement` | `implement_card` |
| `verify-product` | `integration` | `integration_card`; its close also carries `probes`, a copy of `checks` |
| `verify-documentation` | `documentation` | `documentation_card` |
| `verify-design` | `design` | `design_card` |

Every one of them lands the card it checks, so documentation and design cards have a check too, usually with no command ([#969](https://github.com/painted-porch/marcus/issues/969)).

### The finished product is started

The check of an `integration` card is the only one that sees the whole product ([#980](https://github.com/painted-porch/marcus/issues/980)).
After the commands on the card, the verifier starts the product itself, the way the builder's evidence says:

| Evidence | What it is |
| --- | --- |
| `start_command` | a command that ends by itself, such as `node src/main.js --help`; it passes when it exits 0 within 5 minutes |
| `start_command` with `readiness_probe` | a program that keeps running, such as `npm start`, and a command that succeeds once it answers, such as `curl -f http://localhost:3000`; it passes when the probe succeeds within 60 seconds, and the program is then stopped |
| `verifications` | more of the same: a list of `{"command": ..., "readiness_probe": ...}` |

These only add to the commands written on the card at setup, which always run, so an easy command buys nothing.
They run in the clean checkout of the builder's commit, with the packages its builder installed; a command that names a folder of the project by its path is sent back, because it would start what is in that folder.
A builder that names none is not refused, and the close then says that nobody but the builder has started the product.

### When the machine is at fault

Some checks cannot be made, whatever the work is like:

- a program that a command on the card names is not installed;
- the commit cannot be checked out;
- another program already answers the product's probe, often a server that a builder left running;
- the work passes, but `main` cannot be moved.

Nothing is sent back then, because no builder can put it right.
The verifier parks its card with `request_task_park` (kernel contract 2.23.0): a comment on the card tells a person what is wrong and what to do, and the verifier tries again every five minutes.
On an older kernel it writes the reason in the card's progress and stops with `cannot_check` or `cannot_land`.

### Failed work goes back

When a check fails, the verifier sends the work back while it still holds its own card ([#965](https://github.com/painted-porch/marcus/issues/965)).
The order matters: closing a card releases its holder, and the kernel refuses a redo from an agent holding nothing.
So it records the reasons with `log_decision` against its card, then calls `request_task_redo` on the `implement` card with `defect_type: implementation_gap`.
From kernel contract 2.9.0 the kernel resets the `verify` card with the redo and releases the verifier's claim, so the card is offered again only once the work is redone, and the card waiting on it stays unclaimable meanwhile.
The kernel allows three redos of a card; when it refuses a fourth, the verifier declines its card with `request_task_decline`: the work could not be verified.
A card whose builder named no commit is sent back the same way; a card set up without its commands is declined, since no redo can fix that.
On a kernel before 2.9.0 the redo is sent, but the `verify` card stays held until its claim lapses.
It registers with the role `verifier`; a project should offer its other cards only to builders (`offered_to_roles`, kernel contract 2.7.0), because no kernel tool lets an agent hand back a card it was offered.

#### Reviewing the code

Started with `--review`, the verifier also reviews the code of an `implement` card once every command has passed ([#975](https://github.com/painted-porch/marcus/issues/975)).
It needs the input `checked_card` on the `verify` card: the name, description, labels and criteria of the card it checks, written by setup (kernel contract 2.19.0 and later).
Without it nothing is reviewed.
With it every such card is, whatever its labels ([#16](https://github.com/painted-porch/marcus-software/issues/16)): setup writes `checked_card` only on the check of a card that makes code.

| The card's own tests | The model | The work |
| --- | --- | --- |
| fail | is not asked | goes back |
| pass | finds a fault | passes; the fault is in the close's evidence |
| there are none | finds a fault | goes back, at most twice, and not twice for the same fault |
| pass, or there are none | cannot be asked | passes; the evidence says that nobody reviewed it |
| none, and the card lists no criteria | finds a fault, going by the description | passes; the fault is in the close's evidence |

Work in files the review cannot read (SQL, shell scripts, settings), or that only removes code, passes in the same way as when the model cannot be asked.

A model's word alone never ends a card: the kernel gives a card up after three redos, with everything that waits for it.
So when no redo is left and only the model objects, the work passes and the evidence says why.
The model's whole answer goes to the verifier's log whenever it names a fault.
The close's `review` field holds `result` (`clear`, `objected` or `not_done`), `tests` (`passed` or `none`), `faults` and `why`.

The model is asked through Claude Code, so `claude` must be installed and signed in, and the review uses that subscription.
`--review-model` chooses the model; the default is `claude-haiku-4-5`.
What it spent is reported to the kernel with `report_cost`, against the `verify` card.

#### Putting the work on `main`

The verifier lands passing work itself ([#968](https://github.com/painted-porch/marcus/issues/968)), before it closes its card, because the close opens the cards that build on that work.
It lands only the files the card's own commits changed, at the commit that was checked.
Another session's change to the same file is kept; a real conflict changes nothing, and the card goes back to its builder with the reason.
The new commit is built without touching any folder, and `main` then moves in one step or not at all.

The close's `landing.status` says what happened:

| Status | Meaning |
| --- | --- |
| `landed` | the work is now on `main`, in one commit |
| `already_landed` | `main` had it; a kernel older than contract 2.13.0 ([#969](https://github.com/painted-porch/marcus/issues/969)) also merges a builder's work when its card closes, before it is checked |
| `no_changes` | the card changed nothing that `main` lacks |

If the work passes but `main` cannot be moved, the card is not closed, and the verifier waits for a person (above).
Uncommitted files in the way of a landing are moved to `.git/marcus-set-aside/`, and `landing.set_aside` names the folder.
A rejected attempt is remembered under `refs/marcus/rejected/`, so the fix that follows brings that attempt's other files with it.

Run it against a server, in the project's repository:

```bash
python -m marcus_software.verifier --url http://127.0.0.1:4298/mcp --project-id <project> --repo <project folder>
```

It prints one JSON line per card as it works the card, and stops when the board drains.

Worked example, from the zero-spend live check against kernel develop `656f49e5`: a builder closed `implement` card X with commit `d3d2d23a`; asked again, it was offered nothing; the verifier claimed `verify` card Y, ran one command at `d3d2d23a` (exit 0, 0.036 s), and closed Y passed against the kernel's baseline `08466aee`; the card waiting on Y was then claimable.
With a builder whose parser was always wrong (kernel develop, the step 32 live check), the verifier sent X back three times, each time with X and Y back on the board and the card behind Y unclaimable, and declined Y on the fourth failure; with a parser wrong once and then fixed, Y was rejected, then passed, and the card behind it became claimable.

## The one rule: one door

An extension reaches the kernel the way any other client does: over MCP (Model Context Protocol, the wire protocol agents use to call the server's tools), through the [`marcus-toolkit`](https://github.com/painted-porch/marcus-toolkit) client, against a released kernel.
It never imports kernel code.

In this repository that rule is one module and one test.

- `marcus_software/kernel.py` is the only module that imports anything from Marcus.
  It takes exactly three names from the toolkit: `MarcusMCPClient`, `MarcusClientError` and `BoardAgent`, the toolkit's pull-loop agent shell, which the verifier works its cards through.
- `tests/unit/test_kernel_surface.py` fails if any other module imports the toolkit, if any file in the package or its tests imports the kernel's own packages (`src`, `marcus_mcp`), or if `kernel.py` takes a name that is not on the declared list.

Worked example: a module moved here from the kernel still contains `from src.core.models import Task`.
The guard fails and names the file and the import, on the pull request that moved it.
The fix is to carry what the module needs in a tool's reply, not to import it.

A later step that needs more of the toolkit adds the name to the guard's declared list in the same pull request that starts using it, so the list is always the whole dependency.

The door itself is three things:

```python
from marcus_software.kernel import open_agent, open_board

board = open_board("http://127.0.0.1:4298/mcp")   # one MCP handshake
reply = board.call("ping", {"echo": "hello"})     # one tool call, sent once

agent = open_agent("http://127.0.0.1:4298/mcp", "verifier", "<project>",
                   role="verifier", skills=["verify"])  # the toolkit's agent shell
```

A call is sent once and never repeated by the door, because the kernel may already have acted on a call whose reply was lost.
Every failure reaches the caller as `MarcusClientError`.

## Kernel release

This repository runs against Marcus kernel release **`v0.5.1`** (kernel contract 3.0.2).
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
git clone --branch v0.5.1 https://github.com/painted-porch/marcus.git ../marcus-v0.5.1
python -m venv ../kernel-env && ../kernel-env/bin/pip install -e ../marcus-v0.5.1

MARCUS_CHECKOUT=../marcus-v0.5.1 \
MARCUS_KERNEL_PYTHON=../kernel-env/bin/python \
.venv/bin/pytest -m integration
```

Expected: 120 passed, 5 skipped.
The five are the planner's, and run on a kernel of contract 5.0.0 or later.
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
| Planner | the code that turns a prose description into cards on a board; older texts call it the decomposer |
| Verifier | an agent that claims "verify" tasks, checks work it did not write, and reports a verdict |

## Related

- Kernel: [painted-porch/marcus](https://github.com/painted-porch/marcus); the split is decided in `docs/architecture/adr/0013-kernel-and-extensions.md` there.
- This repository's first step: [painted-porch/marcus#957](https://github.com/painted-porch/marcus/issues/957), part of [#935](https://github.com/painted-porch/marcus/issues/935) and epic [#924](https://github.com/painted-porch/marcus/issues/924).
- How to build an extension: `docs/architecture/building-an-extension.md` in the kernel repository.
- Another extension built the same way: [painted-porch/citation-verifier](https://github.com/painted-porch/citation-verifier).
