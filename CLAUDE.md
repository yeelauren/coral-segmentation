# CLAUDE.md

Project instructions for Claude Code in this repository.

## Editing `.claude/agents` and `.claude/skills`

These files tell agents how this codebase behaves, so a wrong sentence becomes a wrong action. They
are also packaged as the `mermaid-ds` plugin (`.claude-plugin/`).

- **Verify behaviour against the code, in full.** Before writing what code does or doesn't do (a
  flag's effect, a default, "validate checks X", "there is no Y"), read the whole function or class
  that implements it, not a `grep` hit or a `head`/`sed` slice. A claim that something is absent
  needs the full definition in view.
- **Check library behaviour in the installed version** (`.venv/lib/python*/site-packages/...` or
  `uv.lock`), not from general knowledge. Example: Albumentations 2.x seeds each `A.Compose`
  separately, so seeding global `random`/NumPy doesn't control augmentation.
- **Existence checks aren't enough.** Paths, `make` targets and names existing says nothing about
  what they do.
- **Say what you didn't verify.** Write "unverified" rather than a confident guess.
- **Ground truth is this repo** (the fork's `stable-2026-10` line) and the live sources a skill
  cites (MERMAID API, Hugging Face, GitHub). Cached reference files go stale; regenerate them
  rather than hand-editing, and record the date in the skill's `SOURCES.md`.
- **After changing agents or skills**, run `claude plugin validate .`, and rerun the routing evals
  in `.claude/skills/using-mermaid-ds/evals/` when routing or descriptions change
  (`claude plugin eval .claude/skills/using-mermaid-ds`; these are billed model runs).
- **Get an independent review** of fact-heavy changes: a reviewer given the code and the changed
  text, not the author's conclusions.
