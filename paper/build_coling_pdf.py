import hashlib
import html
import pathlib
import re
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib import mathtext
from matplotlib.font_manager import FontProperties
from PIL import Image

import markdown


ROOT = pathlib.Path(__file__).resolve().parent
SRC = ROOT / "COLING论文中文草稿_v2.md"
OUT_HTML = ROOT / "COLING论文中文稿_v3.html"
OUT_PDF = ROOT / "COLING论文中文稿_v3.pdf"
MATH_DIR = ROOT / "_math_cache"
CHROME = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe"
)


def read_src() -> str:
    return SRC.read_text(encoding="utf-8")


def normalize_math(tex: str) -> str:
    tex = tex.replace("\\operatorname", "\\mathrm")
    tex = tex.replace("\\text", "\\mathrm")
    tex = re.sub(r"\s+", " ", tex).strip()
    return tex


def render_math(tex: str, display: bool) -> tuple[str, float, float]:
    tex_norm = normalize_math(tex)
    key = hashlib.sha1(f"{display}:{tex_norm}".encode("utf-8")).hexdigest()[:16]
    png = MATH_DIR / f"{key}.png"
    if not png.exists():
        fontsize = 12.0 if display else 10.5
        mathtext.math_to_image(
            tex_norm,
            png,
            prop=FontProperties(size=fontsize),
            dpi=300,
            format="png",
            color="black",
        )
    w_px, h_px = Image.open(png).size
    # Render at 300 dpi, then express the physical size in CSS pixels (96 dpi).
    w_css = w_px * 96.0 / 300.0
    h_css = h_px * 96.0 / 300.0
    rel = png.relative_to(ROOT).as_posix()
    return rel, w_css, h_css


def extract_math(body: str) -> tuple[str, dict[str, str]]:
    replacements: dict[str, str] = {}
    counter = 0

    def repl(m: re.Match) -> str:
        nonlocal counter
        display = m.group(1) is not None
        tex = m.group(1) if display else m.group(2)
        key = f"@@MATH{counter}@@"
        counter += 1
        rel, w, h = render_math(tex, display)
        cls = "math-display" if display else "math-inline"
        if display:
            img = (
                f'<span class="{cls}"><img src="{html.escape(rel, quote=True)}" '
                f'alt="math" style="height:{h:.2f}px;max-width:100%;" /></span>'
            )
        else:
            img = (
                f'<span class="{cls}"><img src="{html.escape(rel, quote=True)}" '
                f'alt="math" style="height:{h:.2f}px;vertical-align:-0.25em;" /></span>'
            )
        replacements[key] = img
        return key

    body = re.sub(r"\$\$(.+?)\$\$", repl, body, flags=re.S)
    body = re.sub(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)", repl, body)
    return body, replacements


def extract_figures(body: str) -> tuple[str, dict[str, str]]:
    replacements: dict[str, str] = {}
    counter = 0

    pattern = re.compile(
        r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)]+)\)"
        r"\s*(?:\*\*(?P<cap>[^*]+)\*\*)?"
    )

    def repl(m: re.Match) -> str:
        nonlocal counter
        key = f"@@FIG{counter}@@"
        counter += 1
        alt = m.group("alt").strip()
        src = m.group("src").strip()
        cap = (m.group("cap") or "").strip()
        if cap:
            cap_html = f"<figcaption>{html.escape(cap)}</figcaption>"
        else:
            cap_html = ""
        img = (
            '<figure class="figure"><img src="'
            + html.escape(src, quote=True)
            + f'" alt="{html.escape(alt, quote=True)}" />'
            + cap_html
            + "</figure>"
        )
        replacements[key] = img
        return key

    body = pattern.sub(repl, body)
    return body, replacements


def build_html() -> str:
    text = read_src()
    mark = "\n## 摘要"
    idx = text.find(mark)
    if idx < 0:
        raise SystemExit("cannot locate abstract section")
    body = text[idx + 1 :]

    # Remove the working notes that should not appear in the manuscript.
    body = body.replace("## 参考文献（候选，部分已核验）", "## 参考文献")
    body = re.sub(r"\n## 附录 A：图表清单.*$", "", body, flags=re.S)

    body, math_repl = extract_math(body)
    body, fig_repl = extract_figures(body)

    md = markdown.Markdown(
        extensions=["tables", "sane_lists", "fenced_code"]
    )
    body_html = md.convert(body)

    for key, val in math_repl.items():
        body_html = body_html.replace(key, val)
    for key, val in fig_repl.items():
        body_html = body_html.replace(key, val)

    # The Markdown table extension may leave a leading thead issue only when
    # content starts with a blank line; this is harmless here.
    return body_html


def full_html(body_html: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>PGTM COLING 中文稿 v3</title>
<style>
@page {{
  size: A4;
  margin: 0.85in 0.7in 0.85in 0.7in;
}}
html, body {{
  margin: 0;
  padding: 0;
}}
body {{
  font-family: "Noto Serif CJK SC", "Source Han Serif SC", "Songti SC", "SimSun", serif;
  font-size: 9.0pt;
  line-height: 1.42;
  color: #111;
}}
.article {{
  column-count: 2;
  column-gap: 0.24in;
  column-rule: none;
}}
.titleblock {{
  column-span: all;
  text-align: center;
  margin-bottom: 8pt;
}}
h1.title {{
  font-size: 15.5pt;
  line-height: 1.2;
  margin: 0 0 4pt;
  font-weight: 700;
}}
.subtitle {{
  font-size: 10pt;
  color: #222;
  margin: 0 0 2pt;
}}
.draftnote {{
  font-size: 7.5pt;
  color: #555;
  margin-top: 2pt;
}}
h2 {{
  font-size: 10.5pt;
  font-weight: 700;
  margin: 9pt 0 4pt;
  break-after: avoid;
}}
h3 {{
  font-size: 9.4pt;
  font-weight: 700;
  margin: 7pt 0 3pt;
  break-after: avoid;
}}
h4 {{
  font-size: 9.0pt;
  font-weight: 700;
  margin: 6pt 0 2pt;
  break-after: avoid;
}}
p {{
  margin: 0 0 4pt;
  text-align: justify;
  hyphens: auto;
}}
ul, ol {{
  margin: 2pt 0 5pt;
  padding-left: 16pt;
}}
li {{
  margin: 1.5pt 0;
}}
strong {{
  font-weight: 700;
}}
code {{
  font-family: "Consolas", "Courier New", monospace;
  font-size: 7.6pt;
}}
.math-display {{
  display: block;
  text-align: center;
  margin: 5pt 0;
}}
.math-inline img {{
  vertical-align: -0.28em;
}}
.figure {{
  break-inside: avoid;
  margin: 7pt 0;
  text-align: center;
}}
.figure img {{
  max-width: 100%;
  height: auto;
}}
.figure figcaption {{
  font-size: 7.4pt;
  line-height: 1.3;
  color: #222;
  text-align: justify;
  margin-top: 2pt;
}}
table {{
  border-collapse: collapse;
  width: 100%;
  margin: 6pt 0;
  font-size: 6.7pt;
  line-height: 1.2;
  break-inside: avoid;
}}
th, td {{
  border: 0.5pt solid #999;
  padding: 1.8pt 3pt;
  text-align: left;
  vertical-align: top;
}}
th {{
  background: #eee;
  font-weight: 700;
}}
tbody tr:nth-child(even) {{
  background: #f7f7f7;
}}
blockquote {{
  margin: 4pt 0;
  padding-left: 8pt;
  border-left: 2pt solid #bbb;
  color: #333;
}}
.references ol {{
  font-size: 7.6pt;
  padding-left: 14pt;
}}
.pagebreak {{
  break-before: page;
}}
</style>
</head>
<body>
<div class="article">
<header class="titleblock">
  <h1 class="title">Privileged-Gap Token Weighting for Selective On-Policy Distillation</h1>
  <p class="subtitle">基于特权间隙的 Token 级选择性 On-Policy 蒸馏（中文稿）</p>
  <p class="draftnote">COLING 长文投稿草稿 · 中文版用于篇幅与表述校对</p>
</header>
{body_html}
</div>
</body>
</html>
"""


def run_chrome(html_path: pathlib.Path, pdf_path: pathlib.Path) -> None:
    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-extensions",
        "--disable-background-networking",
        "--no-pdf-header-footer",
        "--print-to-pdf=" + str(pdf_path),
        "--virtual-time-budget=12000",
        "file:///" + html_path.as_posix(),
    ]
    print("running chrome")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> int:
    MATH_DIR.mkdir(exist_ok=True)
    body_html = build_html()
    OUT_HTML.write_text(full_html(body_html), encoding="utf-8")
    run_chrome(OUT_HTML, OUT_PDF)
    print("wrote", OUT_HTML)
    print("wrote", OUT_PDF)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
