"""Генерация официального PDF-заключения о риске метаболического синдрома.

Использует reportlab с подключением кириллического шрифта (Arial, при
отсутствии — DejaVuSans), чтобы русский текст корректно отображался в PDF.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from core.risk_engine import assess_metabolic_links, load_thresholds

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UNI_LOGO = PROJECT_ROOT / "assets" / "logos" / "university_logo.png"
FAC_LOGO = PROJECT_ROOT / "assets" / "logos" / "faculty_logo.png"

UNIVERSITY_NAME = "Астраханский государственный университет им. В. Н. Татищева"
FACULTY_NAME = "Агро-биологический факультет"
DEPARTMENT_NAME = "кафедра фундаментальной биологии и биомедицины"

ACCENT = colors.HexColor("#006D77")
DARK = colors.HexColor("#1E293B")
GREY = colors.HexColor("#5B6B73")
LIGHT = colors.HexColor("#E0F2F1")
BORDER = colors.HexColor("#CBD5E1")

SEVERITY_COLOR_HEX = {0: "#2e7d32", 1: "#b07c00", 2: "#c62828"}
SEVERITY_LABEL = {0: "Норма", 1: "Погранично", 2: "Нарушение"}

_FONT_PATHS = {
    "Arial": (
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ),
    "Arial-Bold": (
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ),
}
_registered = False


def _register_fonts() -> None:
    global _registered
    if _registered:
        return
    for name, paths in _FONT_PATHS.items():
        for p in paths:
            if Path(p).exists():
                pdfmetrics.registerFont(TTFont(name, p))
                break
        else:
            raise RuntimeError(f"Не найден кириллический шрифт для {name}")
    _registered = True


def _styles() -> dict:
    base = getSampleStyleSheet()

    def st(name, **kw):
        return ParagraphStyle(name, parent=base["Normal"], **kw)

    return {
        "title": st("t", fontName="Arial-Bold", fontSize=15, leading=19, textColor=ACCENT, alignment=TA_CENTER),
        "subtitle": st("s", fontName="Arial", fontSize=9, leading=12, textColor=DARK, alignment=TA_CENTER),
        "h2": st("h2", fontName="Arial-Bold", fontSize=11.5, leading=14, textColor=ACCENT, spaceBefore=8, spaceAfter=3),
        "body": st("b", fontName="Arial", fontSize=9.5, leading=13, textColor=DARK),
        "small": st("sm", fontName="Arial", fontSize=8, leading=10.5, textColor=GREY),
        "cell": st("c", fontName="Arial", fontSize=9, leading=11.5, textColor=DARK),
        "cellb": st("cb", fontName="Arial-Bold", fontSize=9, leading=11.5, textColor=DARK),
    }


def _P(text, style) -> Paragraph:
    return Paragraph(str(text), style)


def _logo(path: Path, max_w: float = 26, max_h: float = 20, max_px: int = 400) -> Image | None:
    """Вернуть Image с сохранением пропорций; логотип уменьшается для встраивания."""
    if not Path(path).exists():
        return None
    with PILImage.open(path) as im:
        im = im.convert("RGBA")
        w_px, h_px = im.size
        scale = min(1.0, max_px / max(w_px, h_px))
        if scale < 1.0:
            im = im.resize((round(w_px * scale), round(h_px * scale)), PILImage.LANCZOS)
        w_px, h_px = im.size
        buf = BytesIO()
        im.save(buf, "PNG", optimize=True)
        buf.seek(0)
    aspect = h_px / w_px
    w = max_w * mm
    h = w * aspect
    if h > max_h * mm:
        h = max_h * mm
        w = h / aspect
    return Image(buf, width=w, height=h)


def build_pdf(patient, result, age, output) -> None:
    """Записать PDF-заключение в output (путь или файловый объект BytesIO)."""
    _register_fonts()
    thresholds = load_thresholds()
    S = _styles()
    sex_norm = patient.sex.strip().upper()
    sex_txt = "Мужской" if sex_norm == "M" else "Женский"
    hdl_thr = thresholds["hdl_mmol_male"] if sex_norm == "M" else thresholds["hdl_mmol_female"]
    waist_thr = thresholds.get("waist_cm_male", 94.0) if sex_norm == "M" else thresholds.get("waist_cm_female", 80.0)

    doc = SimpleDocTemplate(
        output,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
        title="Заключение о риске метаболического синдрома",
    )

    story = []

    # --- Шапка с логотипами ---
    left = _logo(UNI_LOGO) if UNI_LOGO.exists() else ""
    right = _logo(FAC_LOGO) if FAC_LOGO.exists() else ""
    title_block = [
        _P("Прогностическая система оценки риска<br/>метаболического синдрома за 1 минуту", S["title"]),
        Spacer(1, 2 * mm),
        _P(f"{UNIVERSITY_NAME}<br/>{FACULTY_NAME} · {DEPARTMENT_NAME}", S["subtitle"]),
    ]
    header = Table([[left, title_block, right]], colWidths=[40 * mm, 96 * mm, 40 * mm])
    header.setStyle(TableStyle([
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("ALIGN", (1, 0), (1, 0), "CENTER"),
        ("ALIGN", (2, 0), (2, 0), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(header)
    story.append(Spacer(1, 3 * mm))
    story.append(Table([[""]], colWidths=[176 * mm], rowHeights=[0.8 * mm],
                       style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), ACCENT)])))
    story.append(Spacer(1, 4 * mm))

    # --- Данные пациента ---
    story.append(_P("Данные пациента", S["h2"]))
    pat = [
        [_P("Пол", S["cellb"]), _P(sex_txt, S["cell"])],
        [_P("Возраст", S["cellb"]), _P(f"{age} лет", S["cell"])],
        [_P("Рост", S["cellb"]), _P(f"{patient.height_cm:g} см", S["cell"])],
        [_P("Масса тела", S["cellb"]), _P(f"{patient.weight_kg:g} кг", S["cell"])],
    ]
    if result.get("waist_cm"):
        pat.append([_P("Окружность талии", S["cellb"]), _P(f"{result['waist_cm']:g} см", S["cell"])])
    pat_tbl = Table(pat, colWidths=[45 * mm, 70 * mm])
    pat_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(pat_tbl)

    # --- Биохимические и клинические показатели ---
    story.append(_P("Биохимические и клинические показатели", S["h2"]))
    ind_rows = [
        [_P("Показатель", S["cellb"]), _P("Значение", S["cellb"]), _P("Референс", S["cellb"])],
        [_P("Глюкоза натощак", S["cell"]), _P(f"{patient.glucose_mmol:g} ммоль/л", S["cell"]), _P(f"< {thresholds['glucose_fasting_mmol']:g} ммоль/л", S["cell"])],
        [_P("Триглицериды", S["cell"]), _P(f"{patient.triglycerides_mmol:g} ммоль/л", S["cell"]), _P(f"< {thresholds['triglycerides_mmol']:g} ммоль/л", S["cell"])],
        [_P("Холестерин ЛПВП", S["cell"]), _P(f"{patient.hdl_mmol:g} ммоль/л", S["cell"]), _P(f">= {hdl_thr:g} ммоль/л", S["cell"])],
        [_P("ИМТ", S["cell"]), _P(f"{result['bmi']:.1f} кг/м²", S["cell"]), _P(f"< {thresholds['bmi_overweight']:g} кг/м²", S["cell"])],
    ]
    if result.get("waist_cm"):
        ind_rows.append([
            _P("Окружность талии", S["cell"]),
            _P(f"{result['waist_cm']:g} см", S["cell"]),
            _P(f"< {waist_thr:g} см ({'М' if sex_norm == 'M' else 'Ж'})", S["cell"]),
        ])
    ind_rows.append([
        _P("Артериальное давление", S["cell"]),
        _P(f"{patient.systolic_mmhg:g}/{patient.diastolic_mmhg:g}", S["cell"]),
        _P(f"< {thresholds['systolic_mmhg']:g}/{thresholds['diastolic_mmhg']:g} мм рт. ст.", S["cell"]),
    ])
    if "tg_hdl_ratio" in result:
        ind_rows.append([
            _P("Отношение ТГ/ЛПВП", S["cell"]),
            _P(f"{result['tg_hdl_ratio']:.2f}", S["cell"]),
            _P("< 1.75 (ориентир ИР)", S["cell"]),
        ])
    ind_tbl = Table(ind_rows, colWidths=[62 * mm, 55 * mm, 59 * mm])
    ind_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(ind_tbl)

    # --- Интегральная оценка ---
    story.append(_P("Интегральная оценка", S["h2"]))
    story.append(_P(f"TyG-индекс: <b>{result['tyg_index']:.2f}</b>", S["body"]))
    if "continuous_risk_index" in result:
        story.append(_P(f"Индекс метаболической тяжести: <b>{result['continuous_risk_index']:.1f} / 100</b>", S["body"]))
    story.append(_P(f"Нарушено метаболических звеньев: <b>{result['disturbed_links']} из 5</b>", S["body"]))
    story.append(_P(f"Интегральный риск: <b>{result['risk_level']}</b>", S["body"]))

    # --- Статус 4 звеньев ---
    story.append(_P("Статус метаболических звеньев", S["h2"]))
    links = assess_metabolic_links(patient, result, thresholds)
    link_rows = [[_P("Звено", S["cellb"]), _P("Значение", S["cellb"]), _P("Статус", S["cellb"])]]
    for link in links:
        sev = link["severity"]
        status = _P(f'<font color="{SEVERITY_COLOR_HEX[sev]}"><b>{SEVERITY_LABEL[sev]}</b></font>', S["cell"])
        link_rows.append([_P(link["name"], S["cell"]), _P(link["value"], S["cell"]), status])
    link_tbl = Table(link_rows, colWidths=[40 * mm, 104 * mm, 32 * mm])
    link_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(link_tbl)

    # --- Заключение ---
    story.append(_P("Заключение", S["h2"]))
    for line in result["conclusions"]:
        story.append(_P(f"• {line}", S["body"]))

    # --- Дисклеймер ---
    story.append(Spacer(1, 6 * mm))
    story.append(_P(
        "Дисклеймер: сервис предназначен исключительно для образовательных и демонстрационных целей "
        "и не является медицинским изделием. Результаты носят информационный характер и не заменяют "
        "консультацию врача, постановку диагноза или назначение лечения.",
        S["small"],
    ))

    doc.build(story)


def pdf_bytes(patient, result, age) -> bytes:
    """Вернуть PDF-заключение как bytes (для st.download_button)."""
    buf = BytesIO()
    build_pdf(patient, result, age, buf)
    return buf.getvalue()


__all__ = ["build_pdf", "pdf_bytes"]
