import gzip
import io

import numpy as np
import pandas as pd
import pytest

import mifsift as ms


class Reader:
    def __init__(self, data):
        self.value = data
        self.etag = '"first"'
        self.calls = []
        self.bodies = []

    def head_object(self, *, Bucket, Key):
        assert Bucket == "example" and Key.startswith("prefix/")
        self.calls.append("head")
        return {"ContentLength": len(self.value), "ETag": self.etag}

    def get_object(self, *, Bucket, Key, IfMatch, Range=None):
        assert IfMatch == self.etag
        self.calls.append("get")
        data = self.value
        response = {}
        if Range:
            a, b = map(int, Range.removeprefix("bytes=").split("-"))
            response["ContentRange"] = f"bytes {a}-{b}/{len(data)}"
            data = data[a : b + 1]
        body = io.BytesIO(data)
        self.bodies.append(body)
        return dict(Body=body, **response)


def frame():
    rng = np.random.default_rng(86)
    x = rng.normal(size=1500)
    return pd.DataFrame(
        dict(x=x, noise=rng.random(len(x)), y=(x + rng.normal(size=len(x)) > 1).astype(int))
    )


@pytest.mark.parametrize("compressed", [True, False])
def test_s3_csv_repeatable_fit_and_transform(compressed):
    payload = frame().to_csv(index=False).encode()
    client = Reader(gzip.compress(payload) if compressed else payload)
    path = "s3://example/prefix/data.csv" + (".gz" if compressed else "")
    data = ms.BatchSource(path, client=client, batch_size=103)
    ref = pd.read_csv(io.BytesIO(payload))
    pd.testing.assert_frame_equal(pd.concat(data()), ref)
    fit = ms.auto_select(data, "y", effort="light")
    assert fit.sample_["staged_bytes"] == ref.values.nbytes
    baseline = ms.auto_select(ref, "y", effort="light")
    pd.testing.assert_frame_equal(fit.report_, baseline.report_)
    result = pd.concat(fit.transform_batches(data, batch_size=50))
    pd.testing.assert_frame_equal(result, baseline.transform(ref))
    s = ms.select_stream(data, "y", method=["mi", "anova"], device="cpu", fit_rows=405)
    assert s.shape[0] == 4
    assert len(client.calls) >= 8 and all(item.closed for item in client.bodies)
    client.etag = '"second"'
    with pytest.raises(OSError, match="changed"):
        list(data)


def test_parquet_local_and_s3_projection(tmp_path):
    pytest.importorskip("pyarrow")
    df = frame()
    file = tmp_path / "sample.parquet"
    df.to_parquet(file, index=False, row_group_size=100)
    client = Reader(file.read_bytes())
    for input in [
        ms.BatchSource(file, columns=["y", "x"], batch_size=72),
        ms.BatchSource(
            "s3://example/prefix/x.parquet", columns=["y", "x"], client=client, batch_size=72
        ),
    ]:
        blocks = list(input)
        assert max(map(len, blocks)) <= 72
        pd.testing.assert_frame_equal(pd.concat(blocks), df[["y", "x"]])
    assert client.calls[0] == "head" and all(b.closed for b in client.bodies)


def test_signed_read_only_s3_get():
    pytest.importorskip("boto3")
    import boto3
    from botocore.response import StreamingBody
    from botocore.stub import Stubber

    client = boto3.client(
        "s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test"
    )
    data = b"x,y\n0,0\n2,1\n"
    obj = dict(Bucket="example", Key="foo.csv")
    with Stubber(client) as stub:
        stub.add_response("head_object", dict(ETag='"one"', ContentLength=len(data)), obj)
        stub.add_response(
            "get_object",
            dict(Body=StreamingBody(io.BytesIO(data), len(data))),
            dict(**obj, IfMatch='"one"'),
        )
        assert next(iter(ms.BatchSource("s3://example/foo.csv", client=client))).y.sum() == 1
        stub.assert_no_pending_responses()


def test_local_replacement_and_missing_values(tmp_path):
    path = tmp_path / "event.csv"
    path.write_text("x,y\n1,0\n,1\n")
    source = ms.BatchSource(path, columns=["y", "x"])
    assert next(source()).x.isna().sum() == 1
    path.write_text("x,y\n1,0\n")
    with pytest.raises(OSError, match="changed"):
        list(source)


@pytest.mark.parametrize(
    "path", ["https://sample.org/data.csv", "s3://user@example/x.csv", "s3://example/"]
)
def test_invalid_location(path):
    with pytest.raises(ValueError):
        list(ms.BatchSource(path, format="csv", client=Reader(b"")))
