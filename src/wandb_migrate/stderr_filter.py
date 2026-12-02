"""Suppress the W&B SDK's monotonic-step warning during run import.

Replaying a run's history onto a target that already holds some of it makes
the SDK drop the rows that already landed:

    wandb: WARNING Tried to log to step 125 that is less than the current
    step 126. Steps must be monotonically increasing, so this data will be
    ignored. See https://wandb.me/define-metric to log data out of order.

That guard is exactly what makes a plain re-import converge instead of
duplicating history, so the warning is the pipeline working — but it is
emitted once per dropped row, which buries the progress output of a large
re-import under thousands of identical lines.

Filtering has to happen at the file-descriptor level, not by wrapping
``sys.stderr``. The message text lives in the ``wandb-core`` binary, and the
core process is spawned inheriting this process's stderr (``stderr=None``),
so it writes to fd 2 directly and never passes through any Python file
object. Redirecting the descriptor also catches Python-side writes, since
``sys.stderr`` targets the same descriptor — so the filter is correct
regardless of which side emits a given line.

Everything written while the filter is installed — including this tool's own
progress output — flows through one pipe and is re-emitted by a single
reader thread, so relative ordering is preserved. Only lines matching the
step-guard pattern are dropped; every other warning stays visible.
"""

from __future__ import annotations

import os
import re
import sys
import threading
from types import TracebackType
from typing import Any

# Matches the SDK's dropped-row warning in both its historical and current
# phrasings. Anchored on the two invariant halves of the sentence rather than
# the full text, so a reworded link or step numbers do not defeat it.
_STEP_GUARD_PATTERN = re.compile(
    r"less than the current step|Steps must be monotonically increasing",
    re.IGNORECASE,
)


def is_step_guard_warning(line: str) -> bool:
    """Whether a stderr line is the SDK's dropped-row step-guard warning."""
    return bool(_STEP_GUARD_PATTERN.search(line))


def _flush_quietly(stream: Any) -> None:
    """Flush a stream, tolerating stream types that refuse to flush.

    Exotic stand-ins for stderr (a seekable read/write file, a closed
    stream) can raise on flush; that must not abort descriptor restoration.
    """
    try:
        stream.flush()
    except (ValueError, OSError, AttributeError):
        pass

class SuppressStepGuardWarnings:
    """Context manager dropping step-guard warnings written to stderr.

    ``dropped_rows`` counts the suppressed lines, which is one per history
    row the SDK refused. Callers sample it around each run to attribute the
    count and report it as a single summary line.

    The filter degrades to a no-op when stderr is not backed by a real file
    descriptor (pytest's capture, a redirected StringIO), so importing under
    test or in an embedded context behaves normally rather than failing.
    """

    def __init__(self) -> None:
        self.dropped_rows = 0
        self._active = False
        self._saved_fd: int | None = None
        self._write_fd: int | None = None
        self._reader: threading.Thread | None = None
        self._lock = threading.Lock()

    def __enter__(self) -> "SuppressStepGuardWarnings":
        try:
            stderr_fd = sys.stderr.fileno()
        except (AttributeError, OSError, ValueError):
            return self
        if stderr_fd < 0:
            return self

        _flush_quietly(sys.stderr)
        read_fd, write_fd = os.pipe()
        self._saved_fd = os.dup(stderr_fd)
        os.dup2(write_fd, stderr_fd)
        os.close(write_fd)
        self._write_fd = stderr_fd
        self._active = True
        # The pump gets its own duplicate of the saved descriptor and closes
        # it itself. The thread can outlive __exit__ (see there), and a thread
        # writing to a descriptor number this class has already closed would
        # write into whatever unrelated file inherited that number next.
        self._reader = threading.Thread(
            target=self._pump,
            args=(read_fd, os.dup(self._saved_fd)),
            daemon=True,
        )
        self._reader.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if not self._active:
            return
        # Restore the descriptor first: that closes the pipe's only writer,
        # so the reader thread sees EOF and drains what is still buffered.
        # A flush failure must never prevent restoration: leaving the
        # descriptor redirected would silently swallow the rest of the
        # migration's output.
        _flush_quietly(sys.stderr)
        assert self._saved_fd is not None
        os.dup2(self._saved_fd, sys.stderr.fileno())
        self._active = False
        # Join so ordering holds for the common case, but do not depend on it:
        # the pump only ends at pipe EOF, and the wandb-core service process
        # spawned inside this block inherits the redirected fd 2 for the rest
        # of the process's life, so the pipe can stay open indefinitely and
        # this join can time out. That is survivable now only because the pump
        # owns its own output descriptor — this close cannot pull it out from
        # under a thread that is still running.
        if self._reader is not None:
            self._reader.join(timeout=5)
            self._reader = None
        os.close(self._saved_fd)
        self._saved_fd = None

    def _pump(self, read_fd: int, out_fd: int) -> None:
        """Re-emit stderr lines, dropping step-guard warnings.

        Owns ``out_fd`` (a duplicate made for this thread) and closes it here,
        so the descriptor stays valid for exactly as long as this thread might
        write to it — including after ``__exit__`` has given up waiting.
        """
        pending = b""
        try:
            while True:
                chunk = os.read(read_fd, 65536)
                if not chunk:
                    break
                pending += chunk
                *lines, pending = pending.split(b"\n")
                for line in lines:
                    self._emit(line + b"\n", out_fd)
            if pending:
                self._emit(pending, out_fd)
        except OSError:
            pass
        finally:
            for fd in (read_fd, out_fd):
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _emit(self, raw: bytes, out_fd: int) -> None:
        text = raw.decode("utf-8", errors="replace")
        if is_step_guard_warning(text):
            with self._lock:
                self.dropped_rows += 1
            return
        try:
            os.write(out_fd, raw)
        except OSError:
            pass
