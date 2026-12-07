## Description
Provide a brief summary of the changes and the reasoning behind them. 

## Related Issue / Ticket
> **Public repository:** Link only public GitHub issues here (e.g. `Closes #123`).
> Never include internal tickets, chat links, staging URLs, private repository citations, or customer/project names in PR titles, descriptions, comments, or commit messages — link *from* internal trackers *to* this PR instead.

## Verification & Test Plan
Explain how you verified these changes. Include any logs, commands, or reproduction steps.

### Checklist
- [ ] My changes follow the existing style and constraints of this repository.
- [ ] **Public-repo hygiene:** My code, docs, every commit (diffs, messages, and author/committer emails), PR title, and PR description contain no customer/client names or project names, no internal URLs/tickets/chat links/staging hosts, no private repo citations, and no credentials, API keys, or local bundles.
- [ ] I have run `scripts/check.sh` locally and it passes (CI runs the same gate; see `docs/testing.md`).
- [ ] Every new or changed behavior has a test that **fails without this change** (checked against `main`).
- [ ] New commands/flags are run through `cli.main([...])` in a test and documented in `docs/commands.md` and `AGENTS.md`.
- [ ] Server-facing change: I ran the live suite (`uv run pytest -m live tests/live`, lab instance only), or explained above why not.
