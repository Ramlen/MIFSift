"""Repeatable, read-only CSV and Parquet batches with immutable source identity."""

from __future__ import annotations

import io
import os
import shutil
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from .resources import memory_budget


class _Ranges(io.RawIOBase):
    """A seekable object for the Parquet footer and projected column chunks."""

    def __init__(self, client, request, size):
        self._client = client
        self._request = request
        self._size = size
        self._position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._position

    def seek(self, offset, whence=os.SEEK_SET):
        if whence not in (0, 1, 2):
            raise ValueError("Invalid seek origin")
        position = (0, self._position, self._size)[whence] + offset
        if position < 0:
            raise ValueError("Invalid negative offset")
        self._position = position
        return position

    def readinto(self, buffer):
        start = self._position
        length = min(len(buffer), self._size - start, 8 << 20)
        if length <= 0:
            return 0
        response = self._client.get_object(
            **self._request, Range=f"bytes={start}-{start + length - 1}"
        )
        with closing(response["Body"]) as body:
            if (
                response.get("ContentRange", "").split("/")[0]
                != f"bytes {start}-{start + length - 1}"
            ):
                raise OSError("The S3 endpoint did not honor the requested byte range")
            chunk = body.read(length)
            if len(chunk) != length:
                raise OSError("Short S3 read")
            buffer[:length] = chunk
        self._position += length
        return length


class BatchSource:
    """Iterate a local file or one s3://bucket/key. S3 requests use only HEAD and GET.

    Provide an existing client for a custom endpoint. The first read pins object
    identity for all subsequent passes. A new instance opens a new snapshot.
    """

    def __init__(
        self, path, *, columns=None, batch_size=131072, client=None, format=None, csv_options=None
    ):
        self.path = os.fspath(path)
        if not isinstance(self.path, str):
            raise TypeError("path must be a local filename or an S3 URI")
        self.columns = None if columns is None else list(columns)
        if isinstance(columns, str) or (
            self.columns is not None
            and (not self.columns or len(self.columns) != len(set(self.columns)))
        ):
            raise ValueError("columns must be a nonempty sequence of distinct names")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = batch_size
        self.client = client
        name = self.path.lower()
        self.format = format or next(
            (ext for ext in ("csv.gz", "csv", "parquet") if name.endswith("." + ext)), None
        )
        if self.format not in ("csv", "csv.gz", "parquet"):
            raise ValueError("Specify format='csv', 'csv.gz' or 'parquet'")
        self.csv_options = dict(csv_options or {})
        if self.csv_options.keys() & {
            "chunksize",
            "iterator",
            "usecols",
            "compression",
            "filepath_or_buffer",
            "storage_options",
        }:
            raise ValueError("Specify columns, batch_size and format directly on BatchSource")
        if self.csv_options and self.format == "parquet":
            raise ValueError("csv_options apply only to CSV input")
        self._identity = None
        self._remote = self.path.startswith("s3://")
        if not self._remote and ("://" in self.path or client is not None):
            raise ValueError("Use a local path or s3://bucket/key with an optional S3 client")

    def _pin(self, value):
        if self._identity is None:
            self._identity = value
        elif self._identity != value:
            raise OSError("Source changed between passes. Create a new BatchSource")

    @contextmanager
    def _open(self):
        if not self._remote:
            with open(self.path, "rb") as f:

                def identity():
                    st = os.fstat(f.fileno())
                    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns

                self._pin(identity())
                yield f
                self._pin(identity())
            return
        url = urlsplit(self.path)
        if (
            not url.netloc
            or not url.path[1:]
            or url.query
            or url.fragment
            or "@" in url.netloc
            or ":" in url.netloc
        ):
            raise ValueError("Expected s3://bucket/key without embedded credentials or query")
        client = self.client
        if client is None:
            try:
                import boto3
            except ImportError as exc:
                raise ImportError("Install mifsift[io] for Amazon S3") from exc
            client = boto3.client("s3")
        request = dict(Bucket=url.netloc, Key=url.path[1:])
        meta = client.head_object(**request)
        if not meta.get("ETag"):
            raise OSError("S3 input must have an ETag")
        self._pin((meta["ETag"], meta["ContentLength"], meta.get("VersionId")))
        request["IfMatch"] = meta["ETag"]
        if self.format == "parquet":
            source = io.BufferedReader(
                _Ranges(client, request, meta["ContentLength"]), buffer_size=1 << 18
            )
        else:
            source = client.get_object(**request)["Body"]
        with closing(source):
            yield source

    def __iter__(self):
        with self._open() as stream:
            if self.format == "parquet":
                try:
                    import pyarrow.parquet as pq
                except ImportError as exc:
                    raise ImportError("Install mifsift[io] for Parquet") from exc
                reader = pq.ParquetFile(stream)
                if self.columns is not None and set(self.columns) - set(reader.schema_arrow.names):
                    raise ValueError("Unknown Parquet column")
                sizes = reader.metadata
                widest = max(
                    (
                        sizes.row_group(i).total_byte_size // max(1, sizes.row_group(i).num_rows)
                        for i in range(sizes.num_row_groups)
                    ),
                    default=1,
                )
                batch = min(self.batch_size, max(1, memory_budget() // (6 * max(1, widest))))
                start = 0
                for block in reader.iter_batches(
                    batch_size=batch, columns=self.columns, use_threads=False
                ):
                    frame = block.to_pandas(ignore_metadata=True)
                    frame.index = pd.RangeIndex(start, start + len(frame))
                    start += len(frame)
                    yield frame
            else:
                with pd.read_csv(
                    stream,
                    usecols=self.columns,
                    chunksize=self.batch_size,
                    compression="gzip" if self.format == "csv.gz" else None,
                    **self.csv_options,
                ) as reader:
                    for block in reader:
                        yield block if self.columns is None else block[self.columns]

    def __call__(self):
        return iter(self)


@contextmanager
def staged(source):
    """Locally map fixed-width columns. Variable-width columns must fit the budget."""
    budget = memory_budget()
    with TemporaryDirectory(prefix="mifsift-") as tmp:
        root = Path(tmp)
        dtypes = None
        extra = {}
        used = size = rows = 0
        for batch in source:
            if not len(batch):
                continue
            if dtypes is None:
                dtypes = batch.dtypes
                extra = {
                    k: [] for k, d in dtypes.items() if not isinstance(d, np.dtype) or d.hasobject
                }
            elif not batch.dtypes.equals(dtypes):
                raise ValueError(
                    "Column types changed across batches. Specify csv_options={'dtype': ...}"
                )
            total = int(batch.memory_usage(index=False, deep=True).sum())
            if 3 * total + 3 * used > budget:
                raise MemoryError("Reduce batch_size or use select_stream for variable-width data")
            if shutil.disk_usage(root).free < total + (64 << 20):
                raise OSError("Insufficient temporary disk space for automatic fit")
            for i, (k, s) in enumerate(batch.items()):
                if k in extra:
                    used += int(s.memory_usage(index=False, deep=True))
                    extra[k].append(s.copy())
                else:
                    with (root / str(i)).open("ab") as out:
                        s.to_numpy(copy=False).tofile(out)
                        size += s.nbytes
            rows += len(batch)
        if not rows:
            raise ValueError("Empty source")
        data = {
            k: pd.concat(extra[k], ignore_index=True)
            if k in extra
            else np.memmap(root / str(i), dtype=d, shape=rows, mode="r")
            for i, (k, d) in enumerate(dtypes.items())
        }
        frame = pd.DataFrame(data, copy=False)
        try:
            yield frame, size
        finally:
            del frame
            data.clear()
