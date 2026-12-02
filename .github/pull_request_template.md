## Description
Provide a brief summary of the changes and the reasoning behind them. 

## Related Issue / Ticket
Link to any relevant GitHub issues here (e.g. `Closes #123`).

## Verification & Test Plan
Explain how you verified these changes. Include any logs, commands, or reproduction steps.

### Checklist
- [ ] My changes follow the existing style and constraints of this repository.
- [ ] My commits do not include any credentials, API keys, or sensitive local files (like `.env` or local bundles).
- [ ] I have run `scripts/check.sh` locally and it passes (CI runs the same gate; see `docs/testing.md`).
- [ ] Every new or changed behavior has a test that **fails without this change** (checked against `main`).
- [ ] New commands/flags are run through `cli.main([...])` in a test and documented in `docs/commands.md` and `AGENTS.md`.
- [ ] Server-facing change: I ran the live suite (`uv run pytest -m live tests/live`, lab instance only), or explained above why not.
