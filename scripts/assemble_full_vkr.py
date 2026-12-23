"""Сборка полного текста ВКР в единый Word-документ, оформленный по ГОСТ.

Порядок разделов:
    ВВЕДЕНИЕ -> ГЛАВА 1 -> ГЛАВА 2 -> ГЛАВА 3 -> ЗАКЛЮЧЕНИЕ -> СПИСОК ИСТОЧНИКОВ

Оформление: Times New Roman 14 пт, интервал 1,5, выравнивание по ширине,
красная строка 1,25 см, поля 30/10/20/20 мм, таблицы 12 пт, каждая глава
с новой страницы, фрагменты в [...] подсвечиваются жёлтым маркером.

Дополнительно:
    * метки вида `[Вставить Рисунок X.Y: подпись]` заменяются на встроенный
      рисунок из docs/figures/ (ширина 15,5 см, по центру) с подрисуночной
      подписью (Times New Roman, 12 пт, по центру);
    * в нижний колонтитул добавляется номер страницы (PAGE) по центру,
      Times New Roman 12 пт; первая страница без номера.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Mm, Pt

BASE = Path(__file__).resolve().parent.parent
THESIS = BASE / "docs" / "thesis"
FIGURES_DIR = BASE / "docs" / "figures"
OUT = BASE / "docs" / "VKR_50plus_Pages.docx"

FONT = "Times New Roman"
MONO = "Consolas"
BODY_SIZE = 14
TABLE_SIZE = 12
MONO_SIZE = 10
FIGURE_WIDTH = Cm(15.5)

# Соответствие «номер рисунка -> файл изображения»
FIGURE_MAP = {
    "2.1": "arch_diagram.png",
    "3.1": "ui_manual_input.png",
    "3.2": "ui_analytics.png",
    "3.3": "fig1_risk_distribution.png",
    "3.4": "fig2_correlation_heatmap.png",
    "3.5": "fig3_tyg_boxplot.png",
    "3.6": "fig4_roc_curve.png",
}
FIGURE_RE = re.compile(r"^\[Вставить Рисунок\s+(\d+\.\d+):\s*(.*)\]\s*$")

REPORT = {"inserted": [], "missing": []}


# ---------------------------------------------------------------------------
# Разбор Markdown
# ---------------------------------------------------------------------------

def parse_markdown(text: str) -> list[tuple]:
    """Преобразовать markdown в список блоков."""
    blocks: list[tuple] = []
    lines = text.split("\n")
    i, n = 0, len(lines)
    while i < n:
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if s.startswith("```"):
            i += 1
            code: list[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                code.append(lines[i].rstrip())
                i += 1
            i += 1
            blocks.append(("code", code))
            continue
        if s.startswith("#"):
            level = len(s) - len(s.lstrip("#"))
            blocks.append((f"h{level}", s.lstrip("#").strip()))
            i += 1
            continue
        if s.startswith("|"):
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            blocks.append(("table", rows))
            continue
        if s.startswith("$$"):
            i += 1
            body: list[str] = []
            while i < n and not lines[i].strip().startswith("$$"):
                body.append(lines[i].rstrip())
                i += 1
            i += 1
            blocks.append(("math", body))
            continue
        blocks.append(("list" if re.match(r"^\d+\.\s", s) else "para", s))
        i += 1
    return blocks


# ---------------------------------------------------------------------------
# Форматирование
# ---------------------------------------------------------------------------

def _style_run(run, size: int, bold: bool = False, mono: bool = False) -> None:
    name = MONO if mono else FONT
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:cs"), name)


def _clean_inline(text: str) -> str:
    """Убрать inline-математику $...$ и заменить LaTeX-запятые."""
    return re.sub(r"\$([^$]*)\$", lambda m: m.group(1).replace("{,}", ","), text)


def add_rich(paragraph, text: str, size: int, bold: bool = False, mono: bool = False) -> None:
    """Добавить текст с разметкой **bold** и подсветкой [...] жёлтым."""
    text = _clean_inline(text)
    for seg in re.split(r"(\*\*.*?\*\*)", text):
        if not seg:
            continue
        if seg.startswith("**") and seg.endswith("**") and len(seg) > 4:
            add_rich(paragraph, seg[2:-2], size, True, mono)
            continue
        for sub in re.split(r"(\[[^\]]*\])", seg):
            if not sub:
                continue
            hl = sub.startswith("[") and sub.endswith("]")
            run = paragraph.add_run(sub)
            _style_run(run, size, bold, mono)
            if hl:
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW


def _body_par(doc, first_indent: bool = True) -> object:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.first_line_indent = Cm(1.25) if first_indent else Cm(0)
    return p


def write_section_title(doc, title: str, new_page: bool) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = new_page
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run(title.upper())
    _style_run(run, BODY_SIZE, True)


def write_subsection(doc, title: str, level: int) -> None:
    p = _body_par(doc, first_indent=True)
    run = p.add_run(title)
    _style_run(run, BODY_SIZE, True)


def write_table(doc, rows: list[str]) -> None:
    data: list[list[str]] = []
    for r in rows:
        cells = [c.strip() for c in r.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            continue
        data.append(cells)
    if not data:
        return
    ncols = max(len(r) for r in data)
    table = doc.add_table(rows=len(data), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate(data):
        for ci in range(ncols):
            cell = table.cell(ri, ci)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            txt = row[ci] if ci < len(row) else ""
            add_rich(p, txt, TABLE_SIZE, bold=(ri == 0))


def write_figure(doc, num: str, caption: str) -> None:
    """Вставить рисунок по центру с подрисуночной подписью."""
    fname = FIGURE_MAP.get(num)
    fpath = FIGURES_DIR / fname if fname else None
    if not fname or not fpath.exists():
        REPORT["missing"].append(num)
        return
    img = doc.add_paragraph()
    img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img.paragraph_format.first_line_indent = Cm(0)
    img.paragraph_format.line_spacing = 1.0
    img.paragraph_format.space_before = Pt(6)
    img.paragraph_format.space_after = Pt(0)
    img.add_run().add_picture(str(fpath), width=FIGURE_WIDTH)

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Cm(0)
    cap.paragraph_format.line_spacing = 1.0
    cap.paragraph_format.space_before = Pt(4)
    cap.paragraph_format.space_after = Pt(6)
    r = cap.add_run(f"Рисунок {num} – {caption}")
    _style_run(r, TABLE_SIZE, False)
    REPORT["inserted"].append(num)


def write_block(doc, block: tuple) -> None:
    kind = block[0]
    if kind == "h2" or kind == "h3":
        write_subsection(doc, block[1], int(kind[1]))
    elif kind == "para" or kind == "list":
        m = FIGURE_RE.match(block[1])
        if m:
            write_figure(doc, m.group(1), m.group(2))
        else:
            p = _body_par(doc, first_indent=True)
            add_rich(p, block[1], BODY_SIZE)
    elif kind == "table":
        write_table(doc, block[1])
    elif kind == "math":
        p = doc.add_paragraph()
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.first_line_indent = Cm(0)
        add_rich(p, " ".join(block[1]).replace("{,}", ","), BODY_SIZE)
    elif kind == "code":
        for line in block[1]:
            p = doc.add_paragraph()
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(line if line else " ")
            _style_run(run, MONO_SIZE, False, mono=True)


# ---------------------------------------------------------------------------
# Нумерация страниц
# ---------------------------------------------------------------------------

def add_page_number_field(paragraph) -> None:
    """Вставить поле PAGE в абзац (номер текущей страницы)."""
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    rfonts.set(qn("w:ascii"), FONT)
    rfonts.set(qn("w:hAnsi"), FONT)
    rfonts.set(qn("w:cs"), FONT)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(TABLE_SIZE * 2))  # 12 пт = 24 полупункта
    szcs = OxmlElement("w:szCs")
    szcs.set(qn("w:val"), str(TABLE_SIZE * 2))
    rpr.append(rfonts)
    rpr.append(sz)
    rpr.append(szcs)
    run.append(rpr)
    fld.append(run)
    paragraph._p.append(fld)


def setup_page_numbering(doc) -> None:
    """Номер страницы по центру внизу; первая страница без номера."""
    section = doc.sections[0]
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    add_page_number_field(p)


# ---------------------------------------------------------------------------
# Сборка
# ---------------------------------------------------------------------------

def read(path: str) -> str:
    return (THESIS / path).read_text(encoding="utf-8")


def main() -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = Mm(30)
    sec.right_margin = Mm(10)
    sec.top_margin = Mm(20)
    sec.bottom_margin = Mm(20)

    setup_page_numbering(doc)

    total = 0

    # --- ВВЕДЕНИЕ ---
    text = read("00_intro.md")
    total += len(text)
    write_section_title(doc, "ВВЕДЕНИЕ", new_page=False)
    for b in parse_markdown(text):
        if b[0] == "h1":
            continue
        write_block(doc, b)

    # --- ГЛАВЫ 1–3 ---
    chapters = [
        (1, ["01_chapter1_part1.md", "01_chapter1_part2.md"]),
        (2, ["02_chapter2.md"]),
        (3, ["03_chapter3.md"]),
    ]
    for num, files in chapters:
        chapter_title = ""
        blocks: list[tuple] = []
        for f in files:
            t = read(f)
            total += len(t)
            for b in parse_markdown(t):
                if b[0] == "h1":
                    chapter_title = re.sub(r"^\d+\.\s*", "", b[1]).upper()
                else:
                    blocks.append(b)
        write_section_title(doc, f"ГЛАВА {num}. {chapter_title}", new_page=True)
        for b in blocks:
            write_block(doc, b)

    # --- ЗАКЛЮЧЕНИЕ ---
    text = read("04_conclusion.md")
    total += len(text)
    write_section_title(doc, "ЗАКЛЮЧЕНИЕ", new_page=True)
    for b in parse_markdown(text):
        if b[0] == "h1":
            continue
        write_block(doc, b)

    # --- СПИСОК ИСТОЧНИКОВ (убрать ключи цитирования) ---
    refs = read("refs_list.md")
    total += len(refs)
    refs = re.sub(r"^(\s*\d+\.\s*)\([^)]*\)\s*", r"\1", refs, flags=re.M)
    write_section_title(doc, "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ", new_page=True)
    for b in parse_markdown(refs):
        if b[0] == "h1":
            continue
        write_block(doc, b)

    doc.save(OUT)

    pages = math.ceil(total / 1800)
    print(f"Файл сохранён: {OUT}")
    print(f"Рисунков успешно встроено: {len(REPORT['inserted'])}")
    for n in REPORT["inserted"]:
        print(f"  - Рисунок {n} ({FIGURE_MAP[n]})")
    if REPORT["missing"]:
        print(f"Ненайденные файлы/метки рисунков: {REPORT['missing']}")
    else:
        print("Ненайденных файлов: нет")
    print(f"Общее количество знаков с пробелами: {total}")
    print(f"Ориентировочное количество страниц: {pages} (текст, ~1800 знаков/стр.) + "
          f"{len(REPORT['inserted'])} рисунков ≈ {pages + len(REPORT['inserted']) // 2} стр.")


if __name__ == "__main__":
    main()
