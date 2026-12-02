"""Containment checks for paths derived from input outside this process.

Two trust boundaries cross into local filesystem paths:

*Export* joins names supplied by the source server — run-file names behind
media placeholders, artifact manifest entry paths — onto a bundle directory.
Those names originate as user-controlled JSON logged into the source project,
and the W&B SDK joins them with a plain ``os.path.join`` (see
``wandb/apis/public/files.py`` and ``wandb/sdk/artifacts/artifact_manifest_entry.py``),
so a name containing ``..`` writes outside the root it was given.

*Import*, *verify*, and *prune* join relative paths read back out of a bundle
(``bundle_path`` in the run/artifact indexes, ``local_path`` on artifact
entries, media paths in history rows) onto the bundle root. ``Path`` makes
that silently unsafe in a second way: ``Path("/bundle") / "/etc/shadow"`` is
``/etc/shadow`` — an absolute right-hand side discards the root entirely.

These helpers are the one place that refuses such a value. They only reject;
a well-formed relative path is returned unchanged, so callers keep whatever
error handling they already had for an unusable path.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

# Components that are either empty or navigate rather than name something.
_RESERVED = {"", ".", ".."}


class UnsafePathError(ValueError):
    """A path or identifier from external input escapes its intended root."""


def safe_component(value: str, *, kind: str = "path component") -> str:
    """Return ``value`` if it is usable as exactly one directory name.

    For identifiers that become a single path segment (a run id under
    ``runs/``). Separators are rejected outright rather than encoded: a value
    containing one is not an identifier this pipeline produced.
    """
    if not isinstance(value, str) or value in _RESERVED:
        raise UnsafePathError(f"unsafe {kind}: {value!r}")
    if any(char in value for char in ("/", "\\", "\x00")):
        raise UnsafePathError(f"unsafe {kind}: {value!r}")
    return value


def safe_relpath(value: str, *, kind: str = "path") -> str:
    """Validate a multi-segment relative path that must stay under a root.

    Returns ``value`` unchanged. The check is run twice: once on the value as
    written, and once with backslashes read as separators, so a Windows-shaped
    ``..\\..\\x`` is rejected rather than landing as one literal filename here
    and escaping on a platform that does split it.

    Validating a normalized copy while returning the original matters. A
    backslash is an ordinary filename character on POSIX, and the W&B SDK
    preserves it: a run logging ``{"loss\\\\rate": wandb.Image(...)}`` produces
    the run file ``media/images/loss\\rate_0_<hash>.png``. Export stages that
    name verbatim, so anything that later looks the file up has to use the
    same bytes — handing back a normalized path would send the lookup to
    ``.../loss/rate_0_<hash>.png``, which does not exist, and the media would
    be silently dropped.
    """
    if not isinstance(value, str) or not value or "\x00" in value:
        raise UnsafePathError(f"unsafe {kind}: {value!r}")
    literal = PurePosixPath(value)
    separator_normalized = PurePosixPath(value.replace("\\", "/"))
    for candidate in (literal, separator_normalized):
        if candidate.is_absolute() or candidate.drive:
            raise UnsafePathError(f"unsafe {kind} (absolute): {value!r}")
        if any(part in _RESERVED for part in candidate.parts):
            raise UnsafePathError(f"unsafe {kind} (traversal): {value!r}")
    return value


def safe_join(root: Path, value: str, *, kind: str = "path") -> Path:
    """Join ``value`` under ``root``, refusing anything that escapes it.

    The *original* value is joined, never a normalized rewrite of it, so the
    resulting path names the same file the export wrote.
    """
    return assert_within(root, root / safe_relpath(value, kind=kind), kind=kind)


def assert_within(root: Path, path: Path, *, kind: str = "path") -> Path:
    """Confirm ``path`` lies under ``root``; return it unchanged if it does.

    Used to re-check a path produced by someone else — notably the destination
    the W&B SDK reports after a download, since the SDK joins the *server's*
    file name rather than the one that was requested.

    Both sides are resolved so that a symlinked root compares equal (macOS
    ``/tmp`` is a symlink to ``/private/tmp``, which pytest's ``tmp_path``
    inherits), while a symlink *inside* the root pointing outward is still
    caught. ``Path.resolve`` is non-strict, so a path that does not exist yet
    is fine.
    """
    resolved_root = root.resolve()
    resolved = path.resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise UnsafePathError(f"unsafe {kind}: {path} escapes {root}")
    return path
