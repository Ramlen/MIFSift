"""Shape checks on the CLI's standard CSV dialect before pandas projects columns."""

from __future__ import annotations

import bz2
import csv
import gzip
import io
import lzma
import tarfile
import zipfile
from contextlib import ExitStack, contextmanager


def _open(path, stack):
    """Match the compression inferred by pandas, with a single member per archive."""
    tag = path.name.lower()
    if tag.endswith(".zip"):
        source = stack.enter_context(zipfile.ZipFile(path))
        names = [e for e in source.infolist() if not e.is_dir()]
        if len(names) != 1:
            raise ValueError("Expected one CSV in the archive")
        return source.open(names[0])
    if tag.endswith((".tar", ".tar.gz", ".tar.xz", ".tar.bz2")):
        archive = stack.enter_context(tarfile.open(path, "r:*"))
        files = [member for member in archive if member.isfile()]
        if len(files) != 1:
            raise ValueError("Expected one CSV in the archive")
        return archive.extractfile(files[0])
    if tag.endswith(".zst"):
        try:
            import zstandard
        except ImportError as e:
            raise ValueError("Install zstandard to read a .zst file") from e
        return zstandard.open(path, "rb")
    for suffix, module in [(".gz", gzip), (".bz2", bz2), (".xz", lzma)]:
        if tag.endswith(suffix):
            return module.open(path, "rb")
    return path.open("rb")


def _records(stream):
    """Forward original text, including quoted newlines and escaped quotes.

    Reading with usecols alone can discard an extra cell or silently shift
    the first field into the index. Count the fields while decoding, before
    projecting a subset. Plain numeric rows never need a second tokenizer.
    """
    width = None
    for row, line in enumerate(stream, 1):
        if line.isspace():
            continue
        if width is None or '"' in line:
            lines = [line]

            def record(first=line, parts=lines):
                yield first
                for extra in stream:
                    parts.append(extra)
                    yield extra

            fields = next(csv.reader(record(), strict=True))
            line = "".join(lines)
            size = len(fields)
            if width is None:
                if not fields or len(set(fields)) != size or not all(fields):
                    raise ValueError("Expected unique, nonempty CSV column names")
                width = size
        else:
            size = line.count(",") + 1
        if size != width:
            raise ValueError(f"CSV record {row} has {size} cells, expected {width}")
        if "\0" in line:
            raise ValueError("Unexpected NUL character in CSV")
        yield line


class _Reader:
    def __init__(self, stream):
        self._source = _records(stream)

    def read(self, size=-1):
        if size is None or size < 0:
            return "".join(self._source)
        if not size:
            return ""
        lines = []
        for record in self._source:
            lines.append(record)
            size -= len(record)
            if size <= 0:
                break
        return "".join(lines)


@contextmanager
def checked_csv(path):
    """A single pass over one local UTF-8 input, bounded by block and record size."""
    try:
        with ExitStack() as stack:
            raw = stack.enter_context(_open(path, stack))
            text = stack.enter_context(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
            yield _Reader(text)
    except (csv.Error, EOFError, tarfile.TarError, zipfile.BadZipFile, lzma.LZMAError) as e:
        raise ValueError(f"Invalid CSV or archive: {e}") from e
