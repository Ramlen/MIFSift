"""Check the exact published output, including subpath hosting and shared links."""

import argparse
import json
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import tomllib

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
URL = "https://ramlen.github.io/MIFSift/"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.refs = set()
        self.ids = set()
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if value and name == "id":
                self.ids.add(value)
            if value and name in {"href", "src"} and not value.startswith("data:"):
                self.refs.add(value)


def check(folder):
    pages = {}
    for file in folder.rglob("index.html"):
        url = file.relative_to(folder).as_posix().removesuffix("index.html")
        pages[url] = Page(file)
    # These fragments restore a full set of filters, not static document headings.
    explorer = "gallery/results-01011/"
    paths = subprocess.run(
        [
            "node",
            str(ROOT / "check_results.cjs"),
            str(folder / explorer / "index.html"),
            "--routes",
        ],
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=30,
    )
    routes = json.loads(paths.stdout)
    pages[explorer].ids.update(routes)
    print(f"Checked {len(routes)} comparison views and shareable URLs.")
    meta = json.loads((folder / "version.json").read_text())
    index = json.loads((folder / "search.json").read_text())
    for url, _, _, _, headings, fields, _ in index:
        page = pages[url.removeprefix("/")]
        for anchor, _ in headings:
            assert anchor in page.ids, (url, anchor)
        for _, anchor in fields:
            assert anchor in page.ids, (url, anchor)
    assert len({row[0] for row in index}) == len(index)
    manifest = tomllib.loads((REPO / "pyproject.toml").read_text())
    assert manifest["project"]["urls"]["Documentation"] == URL
    for name in ["README.md", "PYPI.md"]:
        source = (REPO / name).read_text()
        assert f"]({URL})" in source, name
        pages[""].refs.update(re.findall(r"\]\((" + re.escape(URL) + r"[^)]*)\)", source))
    count = 0
    for name, page in pages.items():
        for ref in page.refs:
            resolved = urljoin(URL + name, ref)
            if urlsplit(resolved).netloc != urlsplit(URL).netloc:
                continue
            assert resolved.startswith(URL), (name, ref, "escaped the project path")
            target = urlsplit(resolved.removeprefix(URL))
            path = unquote(target.path)
            if path in pages:
                anchor = unquote(target.fragment)
                assert not anchor or anchor in pages[path].ids, (name, ref, "missing anchor")
            else:
                assert (folder / path).is_file(), (name, ref, "missing file")
            count += 1
    print(f"MIFSift {meta['version']}: {len(pages)} HTML pages, {count} local references verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    check(parser.parse_args().out)
