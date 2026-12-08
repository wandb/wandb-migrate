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

The audit uses `ubuntu-26.04-2-cores`, the same GitHub-hosted runner as CI.
Keep the runner's static egress ranges on the organization IP allowlist so
the job token can read PR data and write commit statuses.

The scanner checks both author and committer email addresses stored in Git
commit metadata, using the same exceptions as for email in text. Changing
`Signed-off-by` alone does not change these addresses.

Actions scans PR conversation comments on every audit and reruns the scan
when a comment is created, edited, or deleted. Conversation comments are not
part of Devin's snapshot. Anyone who can comment on the PR can trigger a
rescan; the workflow treats the text as untrusted data and reports only
masked findings. Standalone issues, inline review comments, and review
bodies are not scanned.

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
   A clean rescan preserves a matching Devin pass. Actions records the
   validated verdict, PR number, and title/body snapshot digest in the
   commit status description. Rescans read only the latest audit status
   on the current head and reuse a verdict only if GitHub identifies the
   status creator as GitHub Actions and the PR and digest match. A pattern
   finding still fails the audit; removing it restores success if the
   Devin pass still matches. A Devin failure still requires a new verdict.
   When the original run wrote a summary, clean rescans keep the failure's
   Details link pointed at the original masked findings. A rescan that finds
   new PII links back to those findings from its own summary.
   Older statuses without the marker need a fresh Devin verdict.

At the workflow level, GitHub coalesces queued comment runs per PR without
replacing a queued PR or verdict run. At the job level, every event takes
the same per-PR writer slot and scans current PR data. The shared queue
retains up to 100 waiting jobs instead of replacing a waiting job with
each new arrival. If that queue fills, GitHub cancels new arrivals.
Comment bursts still use Actions minutes and API quota. Metadata changes
and status writes are not atomic: a previous success can remain visible
until the next scan detects a change or finding. If an audit cannot
complete, it attempts to write pending, or failure if it already found
PII. An earlier status can remain if GitHub won't accept the update or
the workflow can't verify the current PR head. Commit statuses also key
on SHA rather than PR number, so PRs sharing a head can share the merge
status even though they cannot reuse each other's Devin verdict.
