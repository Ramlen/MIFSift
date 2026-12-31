"""CSV projection must not hide a change of row width."""

import io
import tarfile
import zipfile

import pandas as pd
import pytest

from mifsift.csv_check import checked_csv


@pytest.mark.parametrize("suffix", [".csv", ".csv.gz", ".csv.bz2", ".csv.xz", ".zip", ".tar.gz"])
def test_utf8_csv_with_quoted_and_multiline_fields(tmp_path, suffix):
    df = pd.DataFrame(
        {"first,field": ['a"c', "test,1", "multi\nline", "тест", "中"], "amount": [1, 2, 3, 4, 5]}
    )
    name = tmp_path / ("a" + suffix)
    df.to_csv(name, index=False, encoding="utf-8-sig", lineterminator="\r\n")
    with checked_csv(name) as stream:
        actual = pd.concat(pd.read_csv(stream, chunksize=1))
    pd.testing.assert_frame_equal(actual, df)
    with checked_csv(name) as stream:
        assert stream.read(0) == ""
        text = "".join(iter(lambda: stream.read(2), ""))
        pd.testing.assert_frame_equal(pd.read_csv(io.StringIO(text)), df)


def test_checks_every_record_after_initial_parse_and_newline_boundaries(tmp_path):
    file = tmp_path / "a.csv"
    file.write_text('a,b,c\n \n1,"2,3",4\n' + "7,3,6\n" * 100000 + "3,4,5,6\n")
    with pytest.raises(ValueError, match=r"4 cells, expected 3"):
        with checked_csv(file) as src, pd.read_csv(src, usecols=["b"], chunksize=71) as rows:
            for z in rows:
                assert list(z) == ["b"]


@pytest.mark.parametrize("archive", ["zip", "tar"])
def test_ambiguous_archives_are_rejected(tmp_path, archive):
    path = tmp_path / ("data." + archive)
    if archive == "zip":
        with zipfile.ZipFile(path, "w") as f:
            for name in ("x.csv", "y.csv"):
                f.writestr(name, "a\n1\n")
    else:
        with tarfile.open(path, "w") as f:
            for name in ("x.csv", "y.csv"):
                info = tarfile.TarInfo(name)
                info.size = 4
                f.addfile(info, io.BytesIO(b"a\n1\n"))
    with pytest.raises(ValueError, match="one CSV"), checked_csv(path):
        pytest.fail("Ambiguous input read")
