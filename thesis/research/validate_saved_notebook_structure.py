"""Read-only checks of the saved executed notebook and exported HTML.

This checks content and embedded images, not browser or HTML layout rendering.
"""
from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
import base64
import json

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/stage2_audit"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def table_cells(table):
    return [[cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])]
            for row in table.find_all("tr")]


def main():
    receipt_path = OUT / "notebook_execution_validation.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    notebook_path = OUT / "Development_Experiment_Companion.ipynb"
    html_path = notebook_path.with_suffix(".html")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    html = html_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")
    checks = []

    def check(name, condition):
        assert condition, name
        checks.append(name)

    for relative, expected in receipt["artifact_hashes"].items():
        check("execution-bound hash " + relative, digest(ROOT / relative) == expected)
    check("20 notebook and HTML cells", len(notebook["cells"]) == len(soup.select(".jp-Cell")) == 20)
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    check("9 executed code cells", len(code) == len(soup.select(".jp-CodeCell")) == 9
          and all(cell["execution_count"] is not None for cell in code))
    check("11 Markdown cells", len(soup.select(".jp-MarkdownCell")) == 11)
    check("no saved error outputs", not any(output.get("output_type") == "error"
          for cell in code for output in cell["outputs"]))
    check("no HTML error output elements", not soup.select(".jp-OutputArea-output.jp-mod-error"))
    check("no replacement characters in UTF-8 HTML", "\ufffd" not in html)
    html_images = soup.find_all("img")
    notebook_images, notebook_tables = [], []
    for cell in code:
        for output in cell["outputs"]:
            data = output.get("data", {})
            if "image/png" in data:
                notebook_images.append(base64.b64decode("".join(data["image/png"])))
            if "text/html" in data:
                part = BeautifulSoup("".join(data["text/html"]), "html.parser")
                notebook_tables.extend(table_cells(table) for table in part.find_all("table"))
    check("exactly three embedded images", len(html_images) == len(notebook_images) == len(receipt["figures"]) == 3)
    for number, (element, notebook_bytes, figure) in enumerate(zip(html_images, notebook_images, receipt["figures"]), 1):
        src = element.get("src", "")
        check(f"figure {number} embedded PNG", src.startswith("data:image/png;base64,"))
        html_bytes = base64.b64decode(src.split(",", 1)[1])
        check(f"figure {number} exact HTML/notebook/extracted bytes",
              html_bytes == notebook_bytes == (ROOT / figure["path"]).read_bytes())
        check(f"figure {number} execution-bound hash", sha256(html_bytes).hexdigest() == figure["sha256"])
    html_tables = [table_cells(table) for table in soup.find_all("table")]
    check("all 13 saved tables exactly match exported HTML cells", len(html_tables) == 13 and html_tables == notebook_tables)
    text = soup.get_text(" ", strip=True)
    for expected in ["44,955", "December residual calibration", "January point/interval evaluation",
                     "No supervisor meeting"]:
        check("scope/results text: " + expected, expected in text)
    files = [receipt_path, notebook_path, html_path] + [ROOT / f["path"] for f in receipt["figures"]]
    record = {
        "status": "passed_structural_content_checks_only",
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "checks_passed": len(checks), "checks": checks,
        "html_cells": 20, "executed_code_cells": 9, "tables": 13, "embedded_pngs": 3,
        "html_layout_rendered": False, "browser_validation_performed": False,
        "scope": "Saved notebook execution metadata, exact table cells and exact embedded PNG bytes; no HTML/CSS layout claim.",
        "script_sha256": digest(Path(__file__)),
        "artifact_hashes": {str(path.relative_to(ROOT)): digest(path) for path in files},
    }
    target = OUT / "notebook_structure_validation_20261013.json"
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": record["status"], "checks_passed": len(checks), "output": str(target)}))


if __name__ == "__main__":
    main()
