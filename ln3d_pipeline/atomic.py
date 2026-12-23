"""
Replacing a file without the chance of leaving half of one.

Every file this pipeline rewrites in place is a file something else later
reads as the truth: the cross-run ledger, the upload registry, a run's
orchestration state. Rewriting one by truncating and writing again has a
window -- bounded by a kill, a full filesystem, or an exhausted inode quota
-- in which what survives is not a corrupt file but a *valid shorter one*.

That distinction is the whole problem. A corrupt file announces itself. A
valid shorter one is read happily, and whatever fell past the cut is simply
gone: pairs read as never attempted, rounds read as never run.

So: write a sibling, flush it to disk, and rename. `os.replace` is atomic
within a filesystem, so a reader sees either the old file or the new one and
never a mixture, and an interrupted write leaves the old one untouched.

    with atomic_write(path) as f:
        json.dump(state, f)

The temporary is removed if the body raises, including on KeyboardInterrupt
and SystemExit -- a half-written temp left in a state directory would be read
as a stray by anything globbing it.
"""

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_write(path, mode: str = "w", **open_kwargs):
    """Yield a file object whose contents replace `path` only on success.

    `path`'s parent directory is created if it does not exist. The temporary
    is made in that same directory, so the rename cannot cross a filesystem
    boundary -- `os.replace` is only atomic within one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, mode, **open_kwargs) as handle:
            yield handle
            # The rename is only as durable as the bytes behind it: without
            # this, a crash soon after can leave the new name pointing at
            # content the filesystem had not yet written.
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def write_text_atomic(path, text: str, **open_kwargs) -> None:
    """`Path.write_text`, without the window where the file is half there."""
    with atomic_write(path, "w", **open_kwargs) as handle:
        handle.write(text)
