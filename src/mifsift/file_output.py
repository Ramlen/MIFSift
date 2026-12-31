"""Write a complete artifact without replacing a pre-existing destination."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def publish_file(path, *, binary=False):
    """Stage in the same directory. A competing writer cannot be overwritten."""
    final = Path(path)
    if final.exists() or final.is_symlink():
        raise FileExistsError(final)
    opts = {} if binary else dict(encoding="utf-8", newline="")
    tmp = NamedTemporaryFile("wb" if binary else "w", dir=final.parent, delete=False, **opts)
    try:
        with tmp:
            yield tmp
            tmp.flush()
            os.fsync(tmp.fileno())
        os.link(tmp.name, final)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
