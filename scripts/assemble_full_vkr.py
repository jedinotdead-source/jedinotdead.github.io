"""Сборка полного текста ВКР в единый Word-документ, оформленный по ГОСТ.

Структура документа:
    Титульный лист (с. 1) -> СОДЕРЖАНИЕ (с. 2, автооглавление) ->
    ВВЕДЕНИЕ -> ГЛАВА 1 -> ГЛАВА 2 -> ГЛАВА 3 -> ЗАКЛЮЧЕНИЕ -> СПИСОК ИСТОЧНИКОВ

Оформление: Times New Roman 14 пт, интервал 1,5, выравнивание по ширине,
красная строка 1,25 см, поля 30/10/20/20 мм, таблицы 12 пт, каждая глава
с новой страницы, фрагменты в [...] подсвечиваются жёлтым маркером.

Дополнительно:
    * метки `[Вставить Рисунок X.Y: подпись]` заменяются на встроенный рисунок;
    * номер страницы (PAGE) в нижнем колонтитуле по центру, 12 пт;
    * титульный лист без номера, нумерация со 2-й страницы;
    * заголовки глав — стиль Heading 1, параграфов — Heading 2, на их основе
      строится автоматическое оглавление (поле TOC с updateFields).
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
from docx.shared import Cm, Mm, Pt, RGBColor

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
    return re.sub(r"\$([^$]*)\$", lambda m: m.group(1).replace("{,}", ","), text)


def add_rich(paragraph, text: str, size: int, bold: bool = False, mono: bool = False) -> None:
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


def setup_styles(doc) -> None:
    """Привести стили Heading 1/2 к ГОСТ: TNR 14 пт, чёрный, полужирный."""
    for name in ("Heading 1", "Heading 2"):
        st = doc.styles[name]
        st.font.name = FONT
        st.font.size = Pt(BODY_SIZE)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)
        rpr = st.element.get_or_add_rPr()
        rfonts = rpr.get_or_add_rFonts()
        rfonts.set(qn("w:ascii"), FONT)
        rfonts.set(qn("w:hAnsi"), FONT)
        rfonts.set(qn("w:cs"), FONT)


def write_section_title(doc, title: str, new_page: bool) -> None:
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.page_break_before = new_page
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run(title.upper())
    _style_run(run, BODY_SIZE, True)


def write_subsection(doc, title: str, level: int) -> None:
    style = "Heading 2" if level == 2 else "Heading 3"
    p = doc.add_paragraph(style=style)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.first_line_indent = Cm(1.25)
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
    font_sz = 10.5 if ncols >= 6 else TABLE_SIZE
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
            add_rich(p, txt, font_sz, bold=(ri == 0))


def write_figure(doc, num: str, caption: str) -> None:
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
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    rfonts.set(qn("w:ascii"), FONT)
    rfonts.set(qn("w:hAnsi"), FONT)
    rfonts.set(qn("w:cs"), FONT)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(TABLE_SIZE * 2))
    szcs = OxmlElement("w:szCs")
    szcs.set(qn("w:val"), str(TABLE_SIZE * 2))
    rpr.append(rfonts)
    rpr.append(sz)
    rpr.append(szcs)
    run.append(rpr)
    fld.append(run)
    paragraph._p.append(fld)


def setup_page_numbering(doc) -> None:
    section = doc.sections[0]
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    add_page_number_field(p)


# ---------------------------------------------------------------------------
# Титульный лист и оглавление
# ---------------------------------------------------------------------------

def write_title_page(doc) -> None:
    def cpar(text: str = "", bold: bool = False, size: int = BODY_SIZE,
             align=WD_ALIGN_PARAGRAPH.CENTER, before: int = 0, after: int = 0,
             spacing: float = 1.25) -> None:
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.line_spacing = spacing
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(after)
        if text:
            _style_run(p.add_run(text), size, bold)

    cpar("МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ РОССИЙСКОЙ ФЕДЕРАЦИИ", size=12)
    cpar("ФЕДЕРАЛЬНОЕ ГОСУДАРСТВЕННОЕ БЮДЖЕТНОЕ ОБРАЗОВАТЕЛЬНОЕ УЧРЕЖДЕНИЕ ВЫСШЕГО ОБРАЗОВАНИЯ "
         "«АСТРАХАНСКИЙ ГОСУДАРСТВЕННЫЙ УНИВЕРСИТЕТ ИМ. В. Н. ТАТИЩЕВА»", bold=True, size=13)
    cpar("Агро-биологический факультет", bold=True, before=6)
    cpar("Кафедра фундаментальной биологии и биомедицины", bold=True)
    cpar("Заочная форма обучения", after=18)
    cpar("ВЫПУСКНАЯ КВАЛИФИКАЦИОННАЯ РАБОТА БАКАЛАВРА", bold=True, size=15, before=8, after=6)
    cpar("ПРОГНОСТИЧЕСКАЯ МОДЕЛЬ ОЦЕНКИ РИСКА РАЗВИТИЯ МЕТАБОЛИЧЕСКОГО "
         "СИНДРОМА НА ОСНОВЕ АНАЛИЗА БИОХИМИЧЕСКОГО ПРОФИЛЯ КРОВИ", bold=True, after=10)
    cpar("Направление подготовки 06.03.01 Биология")
    cpar("Направленность (профиль) «Биомедицина и генетика»", after=18)

    def sign(text: str, highlight_bracket: bool = True) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(8.5)
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        if highlight_bracket:
            add_rich(p, text, BODY_SIZE)
        else:
            _style_run(p.add_run(text), BODY_SIZE, False)

    sign("Выполнил: Абишев Аскар Самиголлаевич")
    sign("Группа ВБЛ-51")
    sign("Научный руководитель: [учёная степень, учёное звание] Трясучев Андрей Валерьевич")
    sign("Нормоконтролёр: ______________")
    sign("Допущен к защите «___» __________ 2027 г.")
    sign("Заведующий кафедрой ______________")
    cpar("", after=10)
    cpar("Астрахань – 2027", bold=True)


def add_toc_field(paragraph) -> None:
    """Вставить поле TOC (автооглавление, уровни 1–2)."""
    p = paragraph._p

    def _r():
        return OxmlElement("w:r")

    r1 = _r()
    fc1 = OxmlElement("w:fldChar")
    fc1.set(qn("w:fldCharType"), "begin")
    fc1.set(qn("w:dirty"), "true")
    r1.append(fc1)
    p.append(r1)

    r2 = _r()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = ' TOC \\o "1-2" \\h \\z \\u '
    r2.append(it)
    p.append(r2)

    r3 = _r()
    fc2 = OxmlElement("w:fldChar")
    fc2.set(qn("w:fldCharType"), "separate")
    r3.append(fc2)
    p.append(r3)

    r4 = _r()
    t = OxmlElement("w:t")
    t.text = "Обновите поле для построения оглавления."
    r4.append(t)
    p.append(r4)

    r5 = _r()
    fc3 = OxmlElement("w:fldChar")
    fc3.set(qn("w:fldCharType"), "end")
    r5.append(fc3)
    p.append(r5)


def write_toc(doc) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.5
    _style_run(p.add_run("СОДЕРЖАНИЕ"), BODY_SIZE, True)

    t = doc.add_paragraph()
    t.paragraph_format.line_spacing = 1.5
    add_toc_field(t)


def setup_update_fields(doc) -> None:
    """Заставить Word/LibreOffice обновить поля при открытии."""
    settings = doc.settings.element
    el = OxmlElement("w:updateFields")
    el.set(qn("w:val"), "true")
    settings.append(el)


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

    setup_styles(doc)
    setup_page_numbering(doc)
    setup_update_fields(doc)

    total = 0

    # --- Титульный лист (с. 1) ---
    write_title_page(doc)
    doc.add_page_break()

    # --- СОДЕРЖАНИЕ (с. 2) ---
    write_toc(doc)
    doc.add_page_break()

    # --- ВВЕДЕНИЕ (с. 3) ---
    text = read("00_intro.md")
    total += len(text)
    write_section_title(doc, "ВВЕДЕНИЕ", new_page=False)
    for b in parse_markdown(text):
        if b[0] == "h1":
            continue
        write_block(doc, b)

    # --- ГЛАВЫ 1–3 ---
    chapters = [
        (["01_chapter1_part1.md", "01_chapter1_part2.md"]),
        (["02_chapter2.md"]),
        (["03_chapter3.md"]),
    ]
    for files in chapters:
        chapter_title = ""
        blocks: list[tuple] = []
        for f in files:
            t = read(f)
            total += len(t)
            for b in parse_markdown(t):
                if b[0] == "h1":
                    chapter_title = b[1].upper()
                else:
                    blocks.append(b)
        write_section_title(doc, chapter_title, new_page=True)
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

    # --- СПИСОК ИСТОЧНИКОВ ---
    refs = read("refs_list.md")
    total += len(refs)
    refs = re.sub(r"^(\s*\d+\.\s*)\([^)]*\)\s*", r"\1", refs, flags=re.M)
    write_section_title(doc, "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ", new_page=True)
    for b in parse_markdown(refs):
        if b[0] == "h1":
            continue
        write_block(doc, b)

    doc.save(OUT)

    pages = math.ceil(total / 1800) + 2  # + титул и содержание
    print(f"Файл сохранён: {OUT}")
    print(f"Рисунков успешно встроено: {len(REPORT['inserted'])}")
    for n in REPORT["inserted"]:
        print(f"  - Рисунок {n} ({FIGURE_MAP[n]})")
    if REPORT["missing"]:
        print(f"Ненайденные файлы/метки рисунков: {REPORT['missing']}")
    else:
        print("Ненайденных файлов: нет")
    print(f"Общее количество знаков с пробелами: {total}")
    print(f"Ориентировочное количество страниц: {pages} "
          f"(титул + содержание + текст ~{math.ceil(total / 1800)} + рисунки)")


if __name__ == "__main__":
    main()
