# Roll out the PII audit

Devin alone publishes the `pii-audit` commit status. It sets pending at the
start of the review, then posts success or failure on the reviewed head.
Before publishing a verdict, it rechecks the head, title, and body. The
failure status shows masked findings with safe locations and links to the
first finding in GitHub. If a precise location would expose PII, it links
to the PR instead. Pending and success link to the Devin session.

1. Confirm AppSec and AI-intake approval for processing PR content and
   verify the approved private processing path. Confirm the
   [Devin GitHub App](https://github.com/apps/devin-ai-integration) has
   commit statuses write access and can read this repository's PR data.
2. Land the [trusted review skill](../.claude/skills/pii-audit-review/SKILL.md)
   on the default branch. Configure the Devin automation for
   `wandb/wandb-migrate` only: `pull_request` actions `opened`, `synchronize`,
   `edited`, `reopened`, and `ready_for_review`, on open non-draft PRs from
   the same repository targeting `main`. Have it load the skill from
   `main`. Human approval is not a trigger or prerequisite for this scan.
3. Keep the check optional while testing a same-repo synthetic PR. Verify
   that Devin writes pending and then success on a clean head, fails an
   edit containing a synthetic finding with a mask, safe location, and
   working GitHub link, returns to success when it is removed, and audits
   a push on the new SHA. Confirm an older session cannot publish after the
   title, body, or head changes. Verify via the commit statuses API, not a
   green job.
4. After the live tests pass, require `pii-audit` from Devin integration
   ID `811515` on `main`. Keep existing approval and CI requirements.
   Do not require the separate `Devin Review` check in place of the audit.

## Limits

- Each eligible event starts one Devin session. Comment creation, edits,
  and deletion do not trigger a session. PR conversation comments are
  scanned when a later eligible event runs. Standalone issues, inline
  review comments, review bodies, and forks are out of scope.
- There is no independent scanner. If Devin stalls before posting, a new
  SHA has no required status and cannot merge once enforcement is active.
  If it stalls after posting pending, the required check remains pending.
- Editing a title or body does not change the head SHA. An earlier success
  remains valid until the edit-triggered Devin session posts pending. That
  can take a few minutes, or the success can persist if the session never
  starts. We accept this merge window because the audit targets accidental
  PII disclosures by internal engineers, not deliberate bypasses.
- GitHub does not make the snapshot check and status write atomic. Statuses
  are keyed by SHA, so two PRs sharing a head can share a status.
