"""Scrubbing for exception text that gets persisted into a bundle.

Failures during download and upload are recorded rather than raised — a
missing media file must not abort a run export — and the recorded text is
``str(exc)`` from the W&B SDK or ``requests``. Those messages routinely embed
the URL that failed, and object-store URLs behind artifact and run files are
presigned: the query string carries the signature and, depending on the
backend, the access key id.

Those records land in ``media_manifest.json``, ``manifest.json``, the verify
reports, and ``ledgers/*/error.jsonl`` — all files that travel with the
bundle to another machine and get attached to support tickets. Dropping the
query string keeps the diagnostic part of the message (which URL, which
status) without carrying the credential along with it.
"""

from __future__ import annotations

import re

# A URL up to its query string, in the two shapes these messages actually
# take. `requests.HTTPError` renders the absolute URL ("... for url:
# https://host/key?sig=..."), but a connection or retry-exhaustion failure —
# the more common transient object-store outcome — comes from urllib3 and
# renders host and path separately ("Max retries exceeded with url:
# /key?sig=... (Caused by ...)"), with no scheme to anchor on. Matching only
# the first shape would leave the signature in the bundle for exactly the
# failure this exists to cover.
#
# The trailing `=` requirement keeps ordinary prose intact: a sentence ending
# in '?', or a hint like "pass --run-id?", has no key=value after the '?' and
# is left alone. Terminators exclude whitespace and quotes so a URL embedded
# in a longer sentence or a JSON fragment ends where it actually ends.
#
# Each run also excludes the delimiter that ends it: the pre-query run cannot
# contain '?', and the key run cannot contain '?' or '='. Without that, the
# runs can re-scan across the very delimiters being searched for, and the
# pattern backtracks cubically — a pathological string of slashes and question
# marks took 94s at 8KB. Since these paths are applied to str(exc) messages
# that embed attacker-chosen media paths verbatim, that was reachable from a
# single hostile history value.
_URL_WITH_QUERY = re.compile(
    r"((?:https?://|(?<![\w.~%-])/)[^\s\"'<>?]*)\?[^\s\"'<>?=]*=[^\s\"'<>]*"
)

_REDACTED = r"\1?<redacted>"

# Backstop for the same concern: exception text is diagnostic, not a payload,
# and no legitimate message needs to be enormous. Truncating before the regex
# bounds the work regardless of what any future pattern edit does.
_MAX_SCRUB_LEN = 4096


def scrub_secrets(text: str) -> str:
    """Replace query strings in URLs with a redaction marker.

    Non-strings pass through unchanged so callers can apply this to a value
    read out of a loosely-typed payload without checking it first.
    """
    if not isinstance(text, str):
        return text
    if len(text) > _MAX_SCRUB_LEN:
        text = text[:_MAX_SCRUB_LEN] + "... (truncated)"
    return _URL_WITH_QUERY.sub(_REDACTED, text)


def describe_exception(exc: BaseException) -> str:
    """Render an exception for persistence, with any signed URL scrubbed.

    The pipeline records failures rather than raising them, and those records
    land in bundle-resident JSON (``manifest.json``, the mapping files, the
    verify reports) as well as in the ledgers. Routing every such render
    through one helper is what keeps the guarantee stated in
    ``docs/security.md`` true for all of them rather than only the ledger.
    """
    return scrub_secrets(f"{type(exc).__name__}: {exc}")
