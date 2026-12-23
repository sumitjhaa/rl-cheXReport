"""Build the project guide PDF from the HTML parts in this folder.

    python3 docs/guide/build.py [OUT_PDF]

Joins 0*.html in order, fills <!--GLOSSARY--> from docs/GLOSSARY.md (its tables, without the "Used in" column) and
<!--IU_TABLE--> from _iu_table.html, writes guide.html, and prints it to PDF with headless Chrome.
"""
import html
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SECTIONS = ("1", "2", "4", "5", "6", "8")   # GLOSSARY.md sections kept; 3 and 7 are about the v1-era papers only


def inline(s):
    s = html.escape(s.strip(), quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)      # links: keep the text
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    return s


def glossary(md):
    out, keep, title = [], False, ""
    for line in md.splitlines():
        if m := re.match(r"## (\d+)\. (.+)", line):
            keep, title = m[1] in SECTIONS, m[2]
            if keep:
                out.append(f"<h3>{inline(title)}</h3><table class='gl'><tr><th>Term</th><th>Meaning</th><th>Picture to keep in mind</th></tr>")
            continue
        if keep and line.startswith("|") and not re.match(r"\|\s*-", line) and not line.startswith("| Term"):
            cells = [c for c in line.strip().strip("|").split("|")]
            if len(cells) >= 3:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells[:3]) + "</tr>")
        if keep and line.startswith("---"):
            out.append("</table>")
            keep = False
    if keep:
        out.append("</table>")
    text = "\n".join(out)
    assert text.count("<table") == text.count("</table>") == len(SECTIONS), "glossary tables unbalanced"
    return text


def main(pdf=Path.home() / "Desktop" / "CheXReport-v2-Pipeline-Guide.pdf"):
    doc = "\n".join(p.read_text() for p in sorted(HERE.glob("0*.html")))
    doc = doc.replace("<!--GLOSSARY-->", glossary((ROOT / "docs" / "GLOSSARY.md").read_text()))
    doc = doc.replace("<!--IU_TABLE-->", (HERE / "_iu_table.html").read_text())
    assert "<!--" + "GLOSSARY-->" not in doc and "<!--IU_TABLE-->" not in doc
    out = HERE / "guide.html"
    out.write_text(doc)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    out.as_uri()], check=True, capture_output=True)
    print("wrote", pdf)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:]))
