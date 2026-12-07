# Roll out the approval-triggered PII audit

GitHub Actions is the only writer of the `pii-audit` commit status on the PR
head. The Actions job is named `pattern-scan`; do not make that job or a
separate Devin check required. A pattern match fails the gate. Otherwise, a
clean scan stays pending until a Devin review for the same snapshot passes.
Only masked findings appear in Actions Details.

1. Confirm the organization has approved the Devin processing path for raw
   PR content before enabling the automation. Install or authorize the
   dedicated GitHub App on this repository with Contents: write (required to
   send a repository dispatch) and PR read access. Set the Actions repository
   variable `PII_DEVIN_SENDER_ID` to the app bot's numeric GitHub user ID
   (the event's `sender.id`, not the app or installation ID). Do not set this
   to a shared user identity. Without it, dispatch events are not accepted.
2. Configure Devin for `pull_request_review` submitted/approved events on
   open, non-draft PRs into `main`. Have it follow the
   [trusted review skill](../.claude/skills/pii-audit-review/SKILL.md).
   Validate dispatch delivery with synthetic cases before enforcing the gate.
3. Enable **Dismiss stale pull request approvals when new commits are
   pushed**. Require the single `pii-audit` status from GitHub Actions on
   `main` and keep existing approval and CI requirements. A push requires a
   new approval to trigger Devin. Editing the PR title or body also causes the
   Action to reset a clean scan to pending, even on the same head SHA; submit
   a fresh approval after that scan. Re-submit an approval as well if the
   first approval preceded the pattern status or a queued run was superseded.

GitHub may replace queued jobs in a concurrency group; it does not interrupt
the running audit. A successful commit status can remain visible on a title
or body edit until the next Actions run publishes pending; this design does
not make metadata edits and status updates atomic. Commit statuses also key
on SHA rather than PR number, so PRs sharing the same head can share status.
