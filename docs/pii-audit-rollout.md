# Roll out the PII audit

GitHub Actions is the only writer of the `pii-audit` commit status on the PR
head. The Actions job is named `pattern-scan`; do not make that job or a
separate Devin check required. A pattern match fails the gate. Otherwise, a
clean scan stays pending until a Devin review for the same snapshot passes.
Only masked findings appear in Actions Details.
The Action ignores a Devin verdict if its head SHA or snapshot digest no
longer matches the PR. An outdated verdict leaves the existing status alone.

Open PRs from branches in `wandb-migrate`, not from forks. The
`pull_request` workflow and scanner run from the PR merge ref, so only
trusted internal engineers should have permission to push branches in this
repository. The `issue_comment` and `repository_dispatch` workflows still
run from the default branch. Fork PRs are unsupported: the job reports
that and does not publish `pii-audit`.

The scanner checks both author and committer email addresses stored in Git
commit metadata, using the same exceptions as for email in text. Changing
`Signed-off-by` alone does not change these addresses.

Actions scans PR conversation comments on every audit and reruns the scan
when a comment is created, edited, or deleted. Conversation comments are not
part of Devin's snapshot. Inline review comments and review bodies are not
scanned yet.

1. Confirm the organization has approved the Devin processing path for raw
   PR content before enabling the automation. Install or authorize the
   dedicated GitHub App on this repository with Contents: write (required to
   send a repository dispatch) and PR read access. Set the Actions repository
   variable `PII_DEVIN_SENDER_ID` to the app bot's numeric GitHub user ID
   (the event's `sender.id`, not the app or installation ID). Do not set this
   to a shared user identity. Without it, dispatch events are not accepted.
2. Configure Devin for `wandb/wandb-migrate` only, on open, non-draft PRs
   from branches in that repository targeting `main`, for these events:
   - `pull_request_review`: action `submitted`, review state `approved`.
   - `pull_request`: action `synchronize`. Dispatch only if the latest
     submitted review from at least one reviewer is still approved and
     the PR meets the required approval policy.

   Have both triggers follow the
   [trusted review skill](../.claude/skills/pii-audit-review/SKILL.md).
   Validate dispatch delivery with synthetic cases before enforcing the gate.
3. Leave **Dismiss stale pull request approvals when new commits are pushed**
   off. Require the single `pii-audit` status from GitHub Actions on `main`
   and keep existing approval and CI requirements. A push starts a new scan
   and a Devin review attempt. Without a current approval, a clean scan
   stays pending until an approved review triggers Devin. Editing the PR
   title or body also resets a clean scan to pending on the same head SHA.
   A comment event likewise rescans and resets to pending if clean: it
   does not change the digest, but the scan does not reuse an earlier
   dispatch. Submit a fresh approval after a clean scan if it remains
   pending (for example, if Devin ran before the pattern status was
   available or a queued run was superseded).

GitHub may replace queued jobs in a concurrency group; it does not interrupt
the running audit. A successful commit status can remain visible after a
title, body, or comment change until the next Actions run publishes pending; this design does
not make metadata edits and status updates atomic. Commit statuses also key
on SHA rather than PR number, so PRs sharing the same head can share status.
