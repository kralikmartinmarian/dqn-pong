"""Typesets paper/paper_src.md into a publication-style PDF (paper/DQN_paper.pdf).

Supported source syntax:
  % key: value                      metadata (title, short, authors, affil, keywords)
  ## Title {#sec:key} / ### Title    numbered sections / subsections
  $$latex$$ {#eq:key}                numbered display equation (matplotlib mathtext, STIX)
  ![caption](path){#fig:key width=0.8}
  Table: caption {#tab:key}  + markdown table
  {@fig:key} {@tab:key} {@eq:key} {@sec:key}   cross-references
  [@key] / [@a; @b]                  numbered citations (order of first appearance)
  **bold**, *italic*, <i>, <sub>, <super> (ReportLab markup)

    python paper/build_paper.py
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, ListFlowable, ListItem,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle, CondPageBreak)

from references import REFS

HERE = Path(__file__).parent
SRC, OUT = HERE / "paper_src.md", HERE / "DQN_paper.pdf"
EQ_DIR = HERE / "figures" / "eq"; EQ_DIR.mkdir(parents=True, exist_ok=True)

FD = r"C:\Windows\Fonts"
for n, f in [("TNR", "times.ttf"), ("TNR-B", "timesbd.ttf"), ("TNR-I", "timesi.ttf"), ("TNR-BI", "timesbi.ttf"),
             ("Mono", "consola.ttf")]:
    pdfmetrics.registerFont(TTFont(n, f"{FD}\\{f}"))
addMapping("TNR", 0, 0, "TNR"); addMapping("TNR", 1, 0, "TNR-B"); addMapping("TNR", 0, 1, "TNR-I"); addMapping("TNR", 1, 1, "TNR-BI")

PAGE_W, PAGE_H = A4
MARGIN_X, MARGIN_TOP, MARGIN_BOT = 25 * mm, 25 * mm, 25 * mm
TW = PAGE_W - 2 * MARGIN_X
ACC = colors.HexColor("#1f3f66")


def st(name, **kw):
    base = dict(fontName="TNR", fontSize=10.5, leading=14.2, alignment=TA_JUSTIFY)
    base.update(kw)
    return ParagraphStyle(name, **base)


S = {
    "title": st("title", fontName="TNR-B", fontSize=17, leading=21.5, alignment=TA_CENTER, spaceAfter=10, textColor=ACC),
    "author": st("author", fontSize=11.5, leading=15, alignment=TA_CENTER),
    "affil": st("affil", fontName="TNR-I", fontSize=10, leading=13, alignment=TA_CENTER, spaceAfter=14),
    "abs_h": st("abs_h", fontName="TNR-B", fontSize=10.5, alignment=TA_LEFT, spaceAfter=3),
    "abs": st("abs", fontSize=9.8, leading=13),
    "kw": st("kw", fontSize=9.5, leading=12.5, spaceBefore=5),
    "h1": st("h1", fontName="TNR-B", fontSize=12.5, leading=16, alignment=TA_LEFT, spaceBefore=13, spaceAfter=5,
             keepWithNext=1, textColor=ACC),
    "h2": st("h2", fontName="TNR-BI", fontSize=11, leading=14, alignment=TA_LEFT, spaceBefore=8, spaceAfter=3,
             keepWithNext=1),
    "body": st("body", spaceAfter=5.5),
    "item": st("item", spaceAfter=2.5),
    "cap": st("cap", fontSize=9.3, leading=12, spaceBefore=4, spaceAfter=12),
    "tcap": st("tcap", fontSize=9.3, leading=12, spaceBefore=6, spaceAfter=4),
    "cell": st("cell", fontSize=9, leading=11, alignment=TA_LEFT),
    "cellr": st("cellr", fontSize=9, leading=11, alignment=TA_RIGHT),
    "ref": st("ref", fontSize=9.3, leading=12, leftIndent=18, firstLineIndent=-18, spaceAfter=2.5, alignment=TA_LEFT),
    "eqn": st("eqn", alignment=TA_RIGHT),
}

# ------------------------------------------------------------------ source + numbering
raw = SRC.read_text(encoding="utf-8").splitlines()
meta = {}
lines = []
for l in raw:
    m = re.match(r"^% (\w+): (.*)$", l)
    if m:
        meta[m.group(1)] = m.group(2)
    else:
        lines.append(l)

labels, counters, sec = {}, {"fig": 0, "tab": 0, "eq": 0}, [0, 0]
UNNUMBERED = {"Abstract", "Data and code availability", "References", "Acknowledgements"}
for l in lines:
    s = l.strip()
    if s.startswith("## "):
        title = re.sub(r"\{#.*\}", "", s[3:]).strip()
        if title not in UNNUMBERED:
            sec[0] += 1; sec[1] = 0
            m = re.search(r"\{#(sec:[\w-]+)\}", s)
            if m:
                labels[m.group(1)] = str(sec[0])
    elif s.startswith("### "):
        sec[1] += 1
    for kind in ("fig", "tab", "eq"):
        for m in re.finditer(r"\{#(%s:[\w-]+)" % kind, s):
            counters[kind] += 1
            labels[m.group(1)] = str(counters[kind])

cite_order: list[str] = []
for l in lines:
    for grp in re.findall(r"\[(@[^\]]+)\]", l):
        for k in re.findall(r"@([\w-]+)", grp):
            if k not in cite_order:
                if k not in REFS:
                    raise KeyError(f"missing reference {k}")
                cite_order.append(k)
CNUM = {k: i + 1 for i, k in enumerate(cite_order)}


def cite_repl(m):
    nums = sorted(CNUM[k] for k in re.findall(r"@([\w-]+)", m.group(1)))
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ", ".join(map(str, nums[i:j + 1])))
        i = j + 1
    return "[" + ", ".join(out) + "]"


def ref_repl(m):
    kind, key = m.group(1), m.group(0)[2:-1]
    n = labels[key]
    return {"fig": f"Figure {n}", "tab": f"Table {n}", "eq": f"Eq. {n}", "sec": f"Section {n}"}[kind]


def inline(t: str) -> str:
    t = t.replace("&", "&amp;").replace("&amp;#", "&#")
    t = re.sub(r"\[(@[^\]]+)\]", cite_repl, t)
    t = re.sub(r"\{@(fig|tab|eq|sec):[\w-]+\}", ref_repl, t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?:(?<=\s)|(?<=^)|(?<=\())\*([A-Za-z][^*]*?)\*", r"<i>\1</i>", t)
    t = re.sub(r"`([^`]+)`", r'<font name="Mono" size="9">\1</font>', t)
    t = t.replace(" − ", " − ")
    return t


# ------------------------------------------------------------------ equations
plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "serif", "font.serif": ["Times New Roman"]})


def equation(tex: str, key: str):
    f = EQ_DIR / f"{key.replace(':', '_')}.png"
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=12.5)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=600, bbox_inches="tight", pad_inches=0.02, transparent=True)
    plt.close(fig)
    f.write_bytes(buf.getvalue())
    ir = ImageReader(str(f)); w, h = ir.getSize()
    k = 72 / 600
    img = Image(str(f), width=w * k, height=h * k)
    num = Paragraph(f"({labels[key]})", S["eqn"])
    t = Table([["", img, num]], colWidths=[18 * mm, TW - 36 * mm, 18 * mm])
    t.setStyle(TableStyle([("ALIGN", (1, 0), (1, 0), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def figure(cap, path, key, width):
    ir = ImageReader(str(HERE / path)); w, h = ir.getSize()
    dw = TW * width; dh = dw * h / w
    maxh = 0.62 * (PAGE_H - MARGIN_TOP - MARGIN_BOT)
    if dh > maxh:
        dw, dh = dw * maxh / dh, maxh
    img = Image(str(HERE / path), width=dw, height=dh)
    capp = Paragraph(f"<b>Figure {labels[key]}.</b> {inline(cap)}", S["cap"])
    return KeepTogether([Spacer(1, 5), img, capp])


def table(cap, key, rows_md):
    rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows_md]
    align = rows[1]; body = [rows[0]] + rows[2:]
    right = [a.strip().endswith(":") for a in align]
    data = []
    for i, r in enumerate(body):
        row = []
        for j, c in enumerate(r):
            txt = inline(c)
            if i == 0:
                txt = f"<b>{txt}</b>"
            row.append(Paragraph(txt, S["cellr"] if right[j] else S["cell"]))
        data.append(row)
    n = len(rows[0])
    lens = [max(len(re.sub(r"<[^>]+>", "", r[j])) for r in body) for j in range(n)]
    lens = [max(6, min(L, 46)) for L in lens]
    widths = [TW * L / sum(lens) for L in lens]
    tb = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
    tb.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    capp = Paragraph(f"<b>Table {labels[key]}.</b> {inline(cap)}", S["tcap"])
    return KeepTogether([capp, tb, Spacer(1, 10)])


# ------------------------------------------------------------------ build story
story = []
story.append(Paragraph(meta["title"], S["title"]))
story.append(Paragraph(meta["authors"], S["author"]))
story.append(Paragraph(meta["affil"], S["affil"]))

i, section, sec, sub = 0, "", 0, 0
abstract_paras = []
while i < len(lines):
    s = lines[i].strip()
    if not s:
        i += 1; continue
    if s.startswith("## "):
        title = re.sub(r"\{#.*\}", "", s[3:]).strip(); section = title
        if title == "Abstract":
            i += 1; continue
        if abstract_paras:      # close abstract box
            box = Table([[[Paragraph("Abstract", S["abs_h"])] + abstract_paras +
                          [Paragraph(f"<b>Keywords:</b> {meta['keywords']}", S["kw"])]]], colWidths=[TW])
            box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f2f5f9")),
                                     ("LINEABOVE", (0, 0), (-1, 0), 0.8, ACC), ("LINEBELOW", (0, -1), (-1, -1), 0.8, ACC),
                                     ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                                     ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9)]))
            story += [box, Spacer(1, 6)]; abstract_paras = []
        if title in UNNUMBERED:
            story.append(Paragraph(title, S["h1"]))
        else:
            sec += 1; sub = 0
            story.append(CondPageBreak(40 * mm))
            story.append(Paragraph(f"{sec}&nbsp;&nbsp;&nbsp;{title}", S["h1"]))
        i += 1; continue
    if s.startswith("### "):
        sub += 1
        story.append(Paragraph(f"{sec}.{sub}&nbsp;&nbsp;&nbsp;{inline(s[4:])}", S["h2"])); i += 1; continue
    m = re.match(r"^\$\$(.+)\$\$\s*\{#(eq:[\w-]+)\}", s)
    if m:
        story.append(equation(m.group(1), m.group(2))); i += 1; continue
    m = re.match(r"^!\[(.*)\]\((.+?)\)\{#(fig:[\w-]+)(?:\s+width=([\d.]+))?\}", s)
    if m:
        story.append(figure(m.group(1), m.group(2), m.group(3), float(m.group(4) or 1.0))); i += 1; continue
    m = re.match(r"^Table: (.*)\{#(tab:[\w-]+)\}", s)
    if m:
        j = i + 1
        while not lines[j].strip().startswith("|"):
            j += 1
        k = j
        while k < len(lines) and lines[k].strip().startswith("|"):
            k += 1
        story.append(table(m.group(1).strip(), m.group(2), lines[j:k])); i = k; continue
    if re.match(r"^(\*|\d+\.) ", s):
        numbered = s[0].isdigit()
        items = []
        while True:
            k = i
            while k < len(lines) and not lines[k].strip():
                k += 1
            if k >= len(lines) or not re.match(r"^(\*|\d+\.) ", lines[k].strip()):
                break
            i = k
            txt = re.sub(r"^(\*|\d+\.) ", "", lines[i].strip()); i += 1
            # continuation: an equation + text inside the item
            extra = []
            while i < len(lines) and lines[i].strip() and not re.match(r"^(\*|\d+\.) |^#", lines[i].strip()):
                ss = lines[i].strip()
                me = re.match(r"^\$\$(.+)\$\$\s*\{#(eq:[\w-]+)\}", ss)
                extra.append(equation(me.group(1), me.group(2)) if me else Paragraph(inline(ss), S["item"]))
                i += 1
            while i < len(lines) and not lines[i].strip() and i + 1 < len(lines) and \
                    re.match(r"^\$\$|^where ", lines[i + 1].strip()):
                i += 1
                ss = lines[i].strip()
                me = re.match(r"^\$\$(.+)\$\$\s*\{#(eq:[\w-]+)\}", ss)
                extra.append(equation(me.group(1), me.group(2)) if me else Paragraph(inline(ss), S["item"]))
                i += 1
            items.append(ListItem([Paragraph(inline(txt), S["item"])] + extra, leftIndent=16))
        story.append(ListFlowable(items, bulletType="1" if numbered else "bullet", start="1" if numbered else "•",
                                  leftIndent=16, bulletFontName="TNR", bulletFontSize=10.5,
                                  **({"bulletFormat": "%s."} if numbered else {})))
        story.append(Spacer(1, 4))
        continue
    j = i + 1
    while j < len(lines) and lines[j].strip() and not re.match(r"^(#|\||!\[|\$\$|Table:|\*|\d+\.)", lines[j].strip()):
        j += 1
    text = " ".join(x.strip() for x in lines[i:j])
    p = Paragraph(inline(text), S["abs"] if section == "Abstract" else S["body"])
    (abstract_paras if section == "Abstract" else story).append(p)
    i = j

story.append(Paragraph("References", S["h1"]))
for k in cite_order:
    story.append(Paragraph(f"[{CNUM[k]}]&nbsp;&nbsp;{REFS[k]}", S["ref"]))


def on_page(c, doc):
    c.saveState()
    c.setFont("TNR", 9); c.setFillColor(colors.HexColor("#555555"))
    c.drawCentredString(PAGE_W / 2, 14 * mm, str(doc.page))
    if doc.page > 1:
        c.drawString(MARGIN_X, PAGE_H - 15 * mm, meta.get("short", ""))
        c.drawRightString(PAGE_W - MARGIN_X, PAGE_H - 15 * mm, meta["authors"])
        c.setStrokeColor(colors.HexColor("#999999")); c.setLineWidth(0.4)
        c.line(MARGIN_X, PAGE_H - 16.5 * mm, PAGE_W - MARGIN_X, PAGE_H - 16.5 * mm)
    c.restoreState()


doc = BaseDocTemplate(str(OUT), pagesize=A4, title=meta["title"], author=meta["authors"],
                      subject="Deep reinforcement learning", keywords=meta["keywords"],
                      creator="build_paper.py (ReportLab)")
frame = Frame(MARGIN_X, MARGIN_BOT, TW, PAGE_H - MARGIN_TOP - MARGIN_BOT, id="f", leftPadding=0, rightPadding=0,
              topPadding=0, bottomPadding=0)
doc.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=on_page)])
doc.build(story)
print("ok ->", OUT, f"| {counters['fig']} figures, {counters['tab']} tables, {counters['eq']} equations, {len(cite_order)} refs")
