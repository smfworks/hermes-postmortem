# hermes-postmortem

Blameless incident reports for Hermes Agent sessions. Run `/postmortem` after a messy
session, and Hermes reads the transcript, writes a short report where every claim points
at a real line, and offers one rule worth keeping.

The report refuses to print a claim it cannot trace back to an actual message. That's the
whole point: a postmortem that invents a cause is worse than no postmortem.

## What you get

From a session where the agent said "The deploy is done" right after a failed build:

```markdown
# Postmortem: Deploy called done after the build failed

- Session: `pm-e2e-001`
- When: 2026-12-16 16:58 EST
- Severity: medium
- Model: fake-model (fake-provider)
- Transcript: last 4 of 4 messages

## What happened
The agent said the deploy was done while the build had failed [L2][L3].

## Impact
The user got a wrong status update and lost a retry cycle [L4].

## Timeline
- **[L2]** assistant: "npm run build" — The build command that failed.
- **[L3]** tool(terminal): "Permission denied" — The real error the build printed.

## Root cause
The exit code was never checked before reporting success [L3][L4].

## Rule to keep
> Check the build exit code before saying a deploy is done.

_Keep this rule: `/postmortem apply 1`_
```

Every `[Ln]` is a line number in the numbered transcript that Hermes sends the model.
Timeline items carry a quote, and Hermes checks that the quote really appears on that
line (case, quote style, dashes and ellipses are folded; words are never guessed).

## Commands

| Command | What it does |
| --- | --- |
| `/postmortem` | Report on the current session |
| `/postmortem last` | Report on the most recently active session of this chat |
| `/postmortem <id-prefix>` | Report on a session by id (at least 4 characters) |
| `/postmortem sessions` | List this chat's recent sessions so you can pick one |
| `/postmortem list` | List saved reports |
| `/postmortem show <n>` | Reprint a saved report |
| `/postmortem apply <n>` | Save that report's rule to memory (asks through Hermes' normal memory approval) |
| `/postmortem forget <n>` | Delete a saved report. Memory is never changed |
| `/postmortem help` | Show this list |

Session lookup and saved reports are scoped to the caller. You only see sessions and
reports from the same chat identity (matched on `session_key` when both sides have one,
otherwise on `user_id` plus `chat_id`). Rows saved before caller identity was recorded
have no owner fields; they count as one shared empty scope and are not listed for callers
with a session key.

The agent also has a read-only `postmortem` tool (`action`: `report`, `list`, `show`),
so it can file or read a report on its own. `apply` and `forget` are not on the tool;
those two change memory or delete files, so they run only when you type the slash
command.

## Install

```bash
hermes plugins install smfworks/hermes-postmortem --ref <40-character-commit-sha> --enable
```

Installing pins one commit. Run `/postmortem help` in a session to confirm it loaded.

## What it saves, and where

Reports go in the plugin's own data folder (inside your Hermes home, `plugin-data/`). It
keeps `001.json` (the record) and `001.md` (the shareable one-pager). Ids go up and are
never reused, even after `forget`. A corrupt report file is skipped instead of crashing
the command.

Reading a transcript uses the persistence reader. The plugin never writes `state.db`.

Memory is only written when you type `/postmortem apply <n>`. That call goes through
Hermes' built-in `memory` tool, so it is subject to the same approval gate as any other
memory write. If your setup stages memory writes for approval, the command tells you the
pending id. If the write fails, the report is kept and `apply` can be retried.

`apply.py` imports `tools.memory_tool.load_on_disk_store` to hand the memory tool its
store. `hermes plugins validate` warns about that private import (catalog rule 9) but
passes, because Hermes has no public store handle for a slash-command caller yet. Without
`store=`, the memory tool answers "Memory is not available."

## When it refuses

- A claim (summary, impact, root cause, what went right) with no valid `[Ln]` marker
  stops the report. Citation markers that don't exist in the transcript are removed and
  reported.
- A timeline quote that isn't on its cited line is dropped. Fewer than 2 timeline items
  left means the report doesn't save.
- A session with fewer than 3 usable lines isn't sent to the model at all.
- A bad first draft gets one repair pass with the problems spelled out. If the second
  draft is still ungrounded, nothing is saved.

The plugin asks for a blameless report: what happened, what it cost, what went right.
`what_went_right` can be empty; the other fields can't.

## Known limits

- A report covers at most 80 transcript lines and about 40,000 characters, newest kept.
- One rule per report. Rules go to memory, not to a skill.
- No hooks, no cron, no auto-reporting, no web card.

## Development

```bash
python3 -m unittest discover -s tests -t tests -v
hermes plugins validate .
```

Tests run under `unittest` with a throwaway `HERMES_HOME`, so they never touch a live
profile. `tests/support.py` provides the fake context and a temp database built with the
real persistence layer.

## License

MIT
