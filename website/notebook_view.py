"""Render the production walkthrough from its saved, reviewed outputs without a kernel."""

import base64
import json
from html import escape

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt


def _output(result):
    tag = result["output_type"]
    if tag == "stream" and result["name"] == "stdout":
        return '<pre class="nb-output">' + escape("".join(result["text"]).rstrip()) + "</pre>"
    if tag in {"display_data", "execute_result"}:
        data = result["data"]
        if "image/png" in data:
            image = "".join(data["image/png"]).strip()
            assert base64.b64decode(image, validate=True).startswith(b"\x89PNG\r\n\x1a\n")
            return (
                f'<img class="nb-plot" src="data:image/png;base64,{image}" '
                'alt="Число проверок по дням и доля найденных случаев и сумм для двух решений">'
            )
        if "text/html" in data:
            # Only keep plain cells of pandas tables. Do not copy widgets or output HTML.
            table = BeautifulSoup("".join(data["text/html"]), "html.parser").select_one("table")
            chunks = ['<table class="nb-table">']
            for part in ("thead", "tbody"):
                chunks.append(f"<{part}>")
                for row in table.select(f"{part} tr"):
                    chunks.append("<tr>")
                    for cell in row.find_all(["th", "td"]):
                        tag = cell.name
                        chunks.append(f"<{tag}>{escape(cell.get_text(strip=True))}</{tag}>")
                    chunks.append("</tr>")
                chunks.append(f"</{part}>")
            return "".join(chunks) + "</table>"
    raise ValueError(f"Check production notebook output of type {tag}")


def render_notebook(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    markdown = MarkdownIt("commonmark", {"html": False})
    chunks = []
    step = 0
    for cell in notebook["cells"]:
        text = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            chunks.append(markdown.render(text))
            if len(chunks) == 1:
                assert "mifsift[viz]==0.10.11" in text
                chunks.append(
                    '<div class="links"><a href="/production.ipynb" '
                    'download="MIFSift-0.10.11-production.ipynb">Скачать .ipynb</a></div>'
                )
            continue
        step += 1
        assert cell["cell_type"] == "code" and cell["execution_count"] == step
        chunks.append(f'<pre><code class="language-python">{escape(text)}</code></pre>')
        chunks.extend(_output(output) for output in cell["outputs"])
    html = "\n".join(chunks)
    assert step and 'class="nb-plot"' in html and "MIFSift 0.10.11" in html
    return html
