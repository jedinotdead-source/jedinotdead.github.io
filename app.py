"""Веб-сервис «Прогностическая модель оценки риска метаболического синдрома».

Streamlit-приложение: экспресс-оценка за 1 минуту, демо-профили, пакетный
скрининг выборки и научная аналитика. Вся математическая логика вынесена в
пакет core/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Гарантируем импорт пакета core при запуске из любого каталога.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.pdf_report import pdf_bytes  # noqa: E402
from core.risk_engine import (  # noqa: E402
    PatientData,
    assess_metabolic_links,
    evaluate,
    load_thresholds,
)
from core.stats_analyzer import (  # noqa: E402
    CORR_LABELS,
    METRIC_LABELS,
    compare_roc_predictors,
    describe_by_risk,
    enrich_cohort,
    kruskal_wallis_table,
    roc_analysis,
    spearman_correlation,
)

THRESHOLDS = load_thresholds()

# --- Цветовая индикация риска (светофор) ---
RISK_COLORS = {
    "Низкий": "#2e7d32",          # зелёный
    "Умеренный": "#f9a825",       # жёлтый
    "Высокий": "#ef6c00",         # оранжевый
    "Очень высокий": "#c62828",   # красный
}
RISK_ORDER = ["Низкий", "Умеренный", "Высокий", "Очень высокий"]

# --- 6 демо-профилей (совпадают с контрольными случаями ядра) ---
DEMO_PROFILES = [
    ("Демо-профиль №1 · Норма (М)", dict(sex="M", age=35, height_cm=178.0, weight_kg=78.0, waist_cm=0, glucose_mmol=5.0, triglycerides_mmol=1.5, hdl_mmol=1.2, systolic_mmhg=120, diastolic_mmhg=78)),
    ("Демо-профиль №2 · Норма (Ж)", dict(sex="F", age=32, height_cm=165.0, weight_kg=62.0, waist_cm=0, glucose_mmol=5.2, triglycerides_mmol=1.4, hdl_mmol=1.5, systolic_mmhg=118, diastolic_mmhg=75)),
    ("Демо-профиль №3 · Пре-МС", dict(sex="M", age=48, height_cm=180.0, weight_kg=90.0, waist_cm=0, glucose_mmol=5.8, triglycerides_mmol=1.6, hdl_mmol=1.1, systolic_mmhg=128, diastolic_mmhg=82)),
    ("Демо-профиль №4 · Латентная дислипидемия", dict(sex="F", age=45, height_cm=168.0, weight_kg=60.0, waist_cm=0, glucose_mmol=5.1, triglycerides_mmol=2.0, hdl_mmol=1.1, systolic_mmhg=120, diastolic_mmhg=76)),
    ("Демо-профиль №5 · Выраженный МС", dict(sex="M", age=55, height_cm=175.0, weight_kg=105.0, waist_cm=0, glucose_mmol=6.2, triglycerides_mmol=2.2, hdl_mmol=0.95, systolic_mmhg=125, diastolic_mmhg=80)),
    ("Демо-профиль №6 · Тяжёлый МС", dict(sex="F", age=58, height_cm=160.0, weight_kg=120.0, waist_cm=0, glucose_mmol=7.8, triglycerides_mmol=3.0, hdl_mmol=0.8, systolic_mmhg=165, diastolic_mmhg=100)),
]

DEFAULTS = dict(
    sex="M", age=45,
    height_cm=172.0, weight_kg=80.0, waist_cm=0,
    glucose_mmol=5.4, triglycerides_mmol=1.5, hdl_mmol=1.3,
    systolic_mmhg=125, diastolic_mmhg=82,
)

REQUIRED_COLS = [
    "sex", "weight_kg", "height_cm", "glucose_mmol",
    "triglycerides_mmol", "hdl_mmol", "systolic_mmhg", "diastolic_mmhg",
]

DISCLAIMER = (
    "⚠️ **Дисклеймер.** Сервис предназначен исключительно для образовательных "
    "и демонстрационных целей и **не является медицинским изделием**. Результаты "
    "носят информационный характер и не заменяют консультацию врача, постановку "
    "диагноза или назначение лечения. За медицинской помощью обращайтесь к "
    "квалифицированному специалисту."
)

# --- Оформление, шапка и логотипы ---
BASE_DIR = Path(__file__).resolve().parent
CSS_PATH = BASE_DIR / "assets" / "style.css"
UNI_LOGO = BASE_DIR / "assets" / "logos" / "university_logo.png"
FAC_LOGO = BASE_DIR / "assets" / "logos" / "faculty_logo.png"

UNIVERSITY_NAME = "Астраханский государственный университет им. В. Н. Татищева"
FACULTY_NAME = "Агро-биологический факультет"
DEPARTMENT_NAME = "кафедра фундаментальной биологии и биомедицины"
SERVICE_TITLE = "Прогностическая система оценки риска метаболического синдрома"
SERVICE_SUBTITLE = "Экспресс-скрининг за 1 минуту · IDF / JIS / ВНОК · индекс TyG"


def build_patient_from_state(prefix: str = "") -> PatientData:
    """Собрать PatientData из session_state (с опциональным префиксом ключей)."""
    waist_raw = float(st.session_state.get(prefix + "waist_cm", 0))
    return PatientData(
        sex=st.session_state[prefix + "sex"],
        weight_kg=float(st.session_state[prefix + "weight_kg"]),
        height_cm=float(st.session_state[prefix + "height_cm"]),
        glucose_mmol=float(st.session_state[prefix + "glucose_mmol"]),
        triglycerides_mmol=float(st.session_state[prefix + "triglycerides_mmol"]),
        hdl_mmol=float(st.session_state[prefix + "hdl_mmol"]),
        systolic_mmhg=float(st.session_state[prefix + "systolic_mmhg"]),
        diastolic_mmhg=float(st.session_state[prefix + "diastolic_mmhg"]),
        waist_cm=waist_raw if waist_raw > 0 else None,
    )


def system_card(title: str, body_html: str, severity: int) -> str:
    """Карточка метаболического звена (0 — норма, 1 — погранично, 2 — нарушение)."""
    icons = {0: "✅", 1: "⚠️", 2: "🚨"}
    return (
        f"<div class='ms-card ms-card--sev{severity} ms-enter'>"
        f"<div class='ms-card--title'>{icons[severity]} {title}</div>"
        f"<div class='ms-card--body'>{body_html}</div>"
        f"</div>"
    )


def load_css() -> None:
    """Подключить кастомный CSS из assets/style.css."""
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def render_logo(path: Path, alt: str, width: int = 110) -> None:
    """Отрисовать логотип либо аккуратную текстовую заглушку, если файла нет."""
    if path.exists():
        st.image(str(path), width=width)
    else:
        st.markdown(
            f"<div style='border:1px dashed #006D77; border-radius:10px; padding:14px 8px; "
            f"text-align:center; color:#006D77; font-size:12px; line-height:1.35;'>{alt}</div>",
            unsafe_allow_html=True,
        )


def render_header() -> None:
    """Многослойная Parallax-шапка сервиса с логотипами вуза и факультета."""
    col1, col2, col3 = st.columns([1, 5, 1], vertical_alignment="center")
    with col1:
        render_logo(UNI_LOGO, "Логотип<br>университета", 124)
    with col2:
        st.markdown(
            f"""
            <div class="ms-parallax-hero ms-enter">
                <div class="ms-parallax-layer ms-parallax-layer--grid"></div>
                <div class="ms-parallax-layer ms-parallax-layer--orbs"></div>
                <svg class="ms-parallax-wave" viewBox="0 0 1200 90" preserveAspectRatio="none">
                    <path d="M0,60 L210,60 L235,60 L250,24 L265,78 L280,14 L296,68 L312,60 L540,60 L565,60 L580,28 L595,76 L610,18 L626,66 L642,60 L920,60 L945,60 L960,26 L975,76 L990,16 L1006,66 L1022,60 L1200,60"
                          fill="none" stroke="#FFFFFF" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
                <div class="ms-hero-content">
                    <div class="ms-hero-badge">
                        <span class="ms-pulse-dot"></span>
                        <span>{SERVICE_SUBTITLE}</span>
                    </div>
                    <h1 class="ms-hero-title">{SERVICE_TITLE}</h1>
                    <p class="ms-hero-sub">{UNIVERSITY_NAME}</p>
                    <p class="ms-hero-dept">{FACULTY_NAME} · {DEPARTMENT_NAME}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        render_logo(FAC_LOGO, "Логотип<br>факультета", 124)


def render_sidebar_header() -> None:
    """Компактная плашка вверху боковой панели: оба логотипа рядом + название."""
    lcol, rcol = st.columns([1, 1], vertical_alignment="center")
    with lcol:
        render_logo(UNI_LOGO, "Логотип университета", 80)
    with rcol:
        render_logo(FAC_LOGO, "Логотип факультета", 80)
    st.markdown(
        f"<div style='font-weight:700; color:#006D77; font-size:0.9rem; line-height:1.25; margin-top:6px;'>{SERVICE_TITLE}</div>"
        f"<div style='font-size:0.7rem; color:#5B6B73; margin-top:3px;'>{UNIVERSITY_NAME}</div>"
        f"<div style='font-size:0.68rem; color:#5B6B73; margin-top:2px;'>{FACULTY_NAME}</div>",
        unsafe_allow_html=True,
    )


def render_gauge(index_value: float, color: str, height: int = 245) -> None:
    """Отрисовать спидометр интегрального индекса метаболической тяжести (0–100)."""
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=index_value,
            number={"suffix": " / 100", "font": {"size": 30}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#5B6B73"},
                "bar": {"color": color},
                "bgcolor": "white",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 20], "color": "#c8e6c9"},
                    {"range": [20, 40], "color": "#fff9c4"},
                    {"range": [40, 60], "color": "#ffe0b2"},
                    {"range": [60, 100], "color": "#ffcdd2"},
                ],
                "threshold": {"line": {"color": "#1E293B", "width": 3}, "thickness": 0.75, "value": index_value},
            },
        )
    )
    gauge.update_layout(
        height=height,
        margin=dict(l=28, r=28, t=28, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(gauge, width="stretch")


def render_metabolic_links_grid(patient: PatientData, result: dict) -> None:
    """Отрисовать 4 карточки метаболических звеньев с анимацией появления."""
    meta_links = assess_metabolic_links(patient, result, THRESHOLDS)
    cols = st.columns(4)
    for col, link in zip(cols, meta_links):
        with col:
            body = (
                f"<b>{link['value']}</b><br>"
                f"<span style='color:#6B7280;font-size:12px;'>Референс: {link['reference']}</span>"
            )
            st.markdown(system_card(link["name"], body, link["severity"]), unsafe_allow_html=True)


def render_radar_chart(scores: dict, color: str) -> None:
    """Отрисовать лепестковую диаграмму отклонений по 5 осям."""
    labels = list(scores.keys())
    values = list(scores.values())
    radar = go.Figure(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=labels + [labels[0]],
            fill="toself",
            line=dict(color=color, width=2.5),
            name="Отклонение от нормы",
        )
    )
    radar.update_layout(
        polar=dict(radialaxis=dict(range=[0, 1], tickvals=[0, 0.5, 1])),
        showlegend=False,
        height=370,
        margin=dict(l=70, r=70, t=35, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(radar, width="stretch")


def render_what_if_simulator(patient: PatientData, result: dict, key_prefix: str) -> None:
    """Интерактивный симулятор модификации образа жизни (масса тела, глюкоза, ТГ)."""
    c_wl, c_gl, c_tg = st.columns(3)
    with c_wl:
        weight_loss = st.slider(
            "Снижение массы тела", 0, 15, 0, step=1, format="%d%%", key=f"{key_prefix}_wl"
        )
    with c_gl:
        glucose_drop = st.slider(
            "Снижение глюкозы, ммоль/л", 0.0, 2.0, 0.0, step=0.1, format="%.1f", key=f"{key_prefix}_gl"
        )
    with c_tg:
        tg_drop_pct = st.slider(
            "Снижение триглицеридов", 0, 40, 0, step=5, format="%d%%", key=f"{key_prefix}_tg"
        )

    if weight_loss > 0 or glucose_drop > 0 or tg_drop_pct > 0:
        new_weight = patient.weight_kg * (1.0 - weight_loss / 100.0)
        new_glucose = max(2.0, patient.glucose_mmol - glucose_drop)
        new_tg = max(0.2, patient.triglycerides_mmol * (1.0 - tg_drop_pct / 100.0))
        new_waist = patient.waist_cm * (1.0 - 0.7 * weight_loss / 100.0) if patient.waist_cm else None

        new_patient = PatientData(
            sex=patient.sex,
            weight_kg=new_weight,
            height_cm=patient.height_cm,
            glucose_mmol=new_glucose,
            triglycerides_mmol=new_tg,
            hdl_mmol=patient.hdl_mmol,
            systolic_mmhg=patient.systolic_mmhg,
            diastolic_mmhg=patient.diastolic_mmhg,
            waist_cm=new_waist,
        )
        new_result = evaluate(new_patient, thresholds=THRESHOLDS)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(
            "ИМТ (после)",
            f"{new_result['bmi']:.1f} кг/м²",
            delta=f"{new_result['bmi'] - result['bmi']:+.1f}",
            delta_color="inverse",
        )
        m2.metric(
            "Глюкоза (после)",
            f"{new_glucose:.1f} ммоль/л",
            delta=f"{new_glucose - patient.glucose_mmol:+.1f}",
            delta_color="inverse",
        )
        m3.metric(
            "TyG (после)",
            f"{new_result['tyg_index']:.2f}",
            delta=f"{new_result['tyg_index'] - result['tyg_index']:+.2f}",
            delta_color="inverse",
        )
        m4.metric(
            "ТГ/ЛПВП (после)",
            f"{new_result['tg_hdl_ratio']:.2f}",
            delta=f"{new_result['tg_hdl_ratio'] - result['tg_hdl_ratio']:+.2f}",
            delta_color="inverse",
        )
        m5.metric(
            "Нарушено звеньев",
            f"{new_result['disturbed_links']} / 5",
            delta=new_result["disturbed_links"] - result["disturbed_links"],
            delta_color="inverse",
        )

        if new_result["risk_level"] != result["risk_level"]:
            st.success(f"Категория риска: **{result['risk_level']}** → **{new_result['risk_level']}**")
        else:
            st.info(
                f"Категория риска не изменилась (**{result['risk_level']}**): выбранные изменения "
                "недостаточны для перехода на более низкий уровень."
            )
    else:
        st.caption(
            "Подвиньте ползунки, чтобы увидеть прогноз снижения ИМТ, индекса TyG, "
            "коэффициента ТГ/ЛПВП и категории риска."
        )


def render_pdf_download(patient: PatientData, result: dict, age: int, key: str, label: str) -> None:
    """Кнопка скачивания официального PDF-заключения."""
    try:
        data = pdf_bytes(patient, result, age)
        st.download_button(
            label,
            data=data,
            file_name="заключение_метаболический_синдром.pdf",
            mime="application/pdf",
            key=key,
        )
    except Exception as exc:  # pragma: no cover
        st.error(f"Не удалось сформировать PDF: {exc}")


st.set_page_config(
    page_title="Риск метаболического синдрома",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_css()

for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)

# --- Боковая панель ---
with st.sidebar:
    render_sidebar_header()
    st.divider()
    st.markdown("**Параметры пациента (демо-вкладка)**")

    st.caption("Быстрое заполнение для демонстрации:")
    for _i, (_label, _profile) in enumerate(DEMO_PROFILES):
        if st.button(_label, key=f"demo_{_i}", width="stretch"):
            for _k, _v in _profile.items():
                st.session_state[_k] = _v

    st.divider()

    st.selectbox(
        "Пол", ["M", "F"], key="sex",
        format_func=lambda x: "Мужской" if x == "M" else "Женский",
    )
    st.number_input("Возраст, лет", min_value=18, max_value=100, step=1, key="age")
    st.number_input("Рост, см", min_value=120.0, max_value=220.0, step=0.5, key="height_cm")
    st.number_input("Вес, кг", min_value=30.0, max_value=250.0, step=0.5, key="weight_kg")
    st.number_input(
        "Окружность талии, см (0 = оценка по ИМТ)",
        min_value=0, max_value=200, step=1, key="waist_cm",
    )
    st.number_input("Глюкоза натощак, ммоль/л", min_value=2.0, max_value=25.0, step=0.1, key="glucose_mmol")
    st.number_input("Триглицериды, ммоль/л", min_value=0.2, max_value=12.0, step=0.1, key="triglycerides_mmol")
    st.number_input("ЛПВП, ммоль/л", min_value=0.2, max_value=3.5, step=0.05, key="hdl_mmol")
    st.number_input("САД, мм рт. ст.", min_value=70, max_value=250, step=1, key="systolic_mmhg")
    st.number_input("ДАД, мм рт. ст.", min_value=40, max_value=150, step=1, key="diastolic_mmhg")

    st.divider()
    st.caption(DISCLAIMER)

# --- Основная область ---
render_header()

patient = build_patient_from_state("")
result = evaluate(patient, thresholds=THRESHOLDS)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "✍️ Ручной ввод и расчет (1 мин)",
    "🧪 Демо-профили выборки",
    "📊 Пакетный скрининг (CSV)",
    "🔬 Научная аналитика когорты",
    "📚 Методология",
])

# --- Вкладка 1: ручной ввод ---
with tab1:
    st.subheader("Ручной ввод показателей")
    st.caption("Введите данные с бланка анализов и нажмите «Рассчитать риск метаболического синдрома».")

    _defaults = dict(
        sex="M", age=45, height_cm=172.0, weight_kg=80.0, waist_cm=0,
        glucose_mmol=5.2, triglycerides_mmol=1.3, hdl_mmol=1.3,
        systolic_mmhg=120, diastolic_mmhg=80,
    )
    for _k, _v in _defaults.items():
        st.session_state.setdefault("m_" + _k, _v)

    def _reset_form() -> None:
        for _k, _v in _defaults.items():
            st.session_state["m_" + _k] = _v
        st.session_state["manual_done"] = False

    with st.form("manual_form"):
        _ca, _cb = st.columns(2)
        with _ca:
            st.markdown("##### 1. Общие данные и антропометрия")
            st.selectbox(
                "Пол", ["M", "F"], key="m_sex",
                format_func=lambda x: "Мужской" if x == "M" else "Женский",
            )
            st.number_input("Возраст, лет", 18, 100, step=1, key="m_age")
            st.number_input("Рост, см", 120.0, 220.0, step=0.5, key="m_height_cm")
            st.number_input("Вес, кг", 30.0, 250.0, step=0.5, key="m_weight_kg")
            st.number_input(
                "Окружность талии, см (опционально, 0 = использовать ИМТ)",
                0, 200, step=1, key="m_waist_cm",
                help="При значении > 0 критерий ожирения оценивается по порогам IDF/ВНОК (>= 94 см М / >= 80 см Ж).",
            )
            st.markdown("##### 2. Углеводный обмен")
            st.number_input(
                "Глюкоза натощак, ммоль/л", 1.0, 30.0, step=0.1, key="m_glucose_mmol",
                help="Референс 3.3–5.5 ммоль/л",
            )
        with _cb:
            st.markdown("##### 3. Липидный профиль")
            st.number_input(
                "Триглицериды, ммоль/л", 0.2, 12.0, step=0.1, key="m_triglycerides_mmol",
                help="Норма < 1.7 ммоль/л",
            )
            st.number_input(
                "ЛПВП, ммоль/л", 0.2, 3.5, step=0.05, key="m_hdl_mmol",
                help="Норма >= 1.0 (М) / >= 1.3 (Ж) ммоль/л",
            )
            st.markdown("##### 4. Сосудистое русло")
            st.number_input("САД, мм рт. ст.", 70, 250, step=1, key="m_systolic_mmhg")
            st.number_input("ДАД, мм рт. ст.", 40, 150, step=1, key="m_diastolic_mmhg")

        _b1, _b2 = st.columns(2)
        with _b1:
            _submitted = st.form_submit_button(
                "🩺 Рассчитать риск метаболического синдрома",
                type="primary", width="stretch", key="manual_submit",
            )
        with _b2:
            st.form_submit_button(
                "↺ Сбросить к средним значениям",
                width="stretch", key="manual_reset", on_click=_reset_form,
            )

    if _submitted:
        _patient = build_patient_from_state("m_")
        _age = int(st.session_state["m_age"])

        _warnings = []
        if _patient.glucose_mmol > 15.0:
            _warnings.append(
                f"Глюкоза натощак {_patient.glucose_mmol:g} ммоль/л — нереалистично высокое значение "
                "(референс 3.3–5.5). Возможно, перепутана запятая: 5.5 вместо 55."
            )
        if _patient.triglycerides_mmol > 10.0:
            _warnings.append(f"Триглицериды {_patient.triglycerides_mmol:g} ммоль/л — проверьте значение (норма < 1.7).")
        if _patient.hdl_mmol > 3.0:
            _warnings.append(f"ЛПВП {_patient.hdl_mmol:g} ммоль/л — проверьте значение.")
        if _patient.systolic_mmhg <= _patient.diastolic_mmhg:
            _warnings.append("САД должно быть выше ДАД — проверьте введённые значения артериального давления.")

        st.session_state["manual_patient"] = _patient
        st.session_state["manual_age"] = _age
        st.session_state["manual_warnings"] = _warnings
        st.session_state["manual_done"] = True

    if st.session_state.get("manual_done"):
        _patient = st.session_state["manual_patient"]
        _age = st.session_state["manual_age"]
        for _w in st.session_state.get("manual_warnings", []):
            st.warning(_w)

        _result = evaluate(_patient, thresholds=THRESHOLDS)
        _color = RISK_COLORS[_result["risk_level"]]

        st.markdown("---")
        st.subheader("Результаты расчёта")

        if _result["obesity_method"] == "waist":
            st.caption(f"Антропометрический критерий: **окружность талии ({_result['waist_cm']:g} см)** по IDF/ВНОК.")
        else:
            st.caption(f"Антропометрический критерий: **ИМТ ({_result['bmi']:.1f} кг/м²)** (окружность талии не указана).")

        _gcol, _mcol = st.columns([1.8, 1.2])
        with _gcol:
            render_gauge(_result["continuous_risk_index"], _color, height=245)
        with _mcol:
            _r1, _r2 = st.columns(2)
            _r1.metric("Интегральный риск", _result["risk_level"])
            _r2.metric("Нарушено звеньев", f"{_result['disturbed_links']} / 5")
            _r3, _r4 = st.columns(2)
            _r3.metric("TyG-индекс", f"{_result['tyg_index']:.2f}")
            _r4.metric("ТГ / ЛПВП", f"{_result['tg_hdl_ratio']:.2f}")
            st.caption(f"Ср. АД (MAP): **{_result['map_mmhg']:.1f} мм рт. ст.** · Пульсовое АД: **{_result['pulse_pressure_mmhg']:.0f} мм рт. ст.**")

        st.markdown("")
        st.subheader("Статус метаболических звеньев")
        render_metabolic_links_grid(_patient, _result)

        st.markdown("")
        st.subheader("Профиль отклонений от нормы")
        render_radar_chart(_result["axis_scores"], _color)

        st.markdown("")
        st.subheader("Симулятор «Что если?»")
        render_what_if_simulator(_patient, _result, key_prefix="manual")

        st.markdown("")
        st.subheader("Официальное заключение")
        render_pdf_download(
            _patient, _result, _age,
            key="download_pdf_manual",
            label="📄 Скачать PDF-заключение по введённым данным",
        )


# --- Вкладка 2: демо-профили ---
with tab2:
    risk = result["risk_level"]
    links = result["disturbed_links"]
    color = RISK_COLORS[risk]

    st.markdown(
        f"""
        <div class="ms-risk-banner ms-enter" style="background-color:{color};">
            <div style="font-size:14px; letter-spacing:1.5px;">ИНТЕГРАЛЬНЫЙ РИСК</div>
            <div style="font-size:46px; font-weight:800; line-height:1.2;">{risk}</div>
            <div style="font-size:14px; margin-top:6px; opacity:0.95;">Нарушено метаболических звеньев: {links} из 5</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Индекс массы тела", f"{result['bmi']:.1f} кг/м²", result["bmi_category"])
    m2.metric("TyG-индекс", f"{result['tyg_index']:.2f}")
    m3.metric("Отношение ТГ/ЛПВП", f"{result['tg_hdl_ratio']:.2f}")
    m4.metric("Ср. АД (MAP)", f"{result['map_mmhg']:.1f} мм рт. ст.", f"ПД {result['pulse_pressure_mmhg']:.0f}")

    st.markdown("")
    st.subheader("Интегральный индекс метаболического риска")
    render_gauge(result["continuous_risk_index"], color, height=260)
    st.caption("Индекс 0–100 — среднее нормализованное отклонение по 5 метаболическим осям.")

    st.markdown("")
    st.subheader("Разбор 4 метаболических звеньев")
    render_metabolic_links_grid(patient, result)

    st.markdown("")
    st.subheader("Лепестковая диаграмма отклонений от нормы")
    render_radar_chart(result["axis_scores"], color)

    st.markdown("")
    st.subheader("Симулятор «Что если?»: прогноз модификации образа жизни")
    render_what_if_simulator(patient, result, key_prefix="demo")
    st.caption("Симуляция учитывает изменение массы тела, глюкозы натощак и триглицеридов при неизменных ЛПВП и АД.")

    with st.expander("Текстовое заключение"):
        for line in result["conclusions"]:
            st.markdown(f"- {line}")

    st.markdown("")
    st.subheader("Официальное заключение")
    render_pdf_download(
        patient, result, int(st.session_state["age"]),
        key="download_pdf",
        label="📄 Скачать официальный отчёт (PDF)",
    )


# --- Вкладка 3: пакетный скрининг ---
with tab3:
    st.subheader("Пакетный скрининг выборки")
    st.markdown(
        "Загрузите CSV с обязательными колонками `sex, height_cm, weight_kg, glucose_mmol, "
        "triglycerides_mmol, hdl_mmol, systolic_mmhg, diastolic_mmhg` (опционально: `patient_id, age, waist_cm`)."
    )

    sample_path = BASE_DIR / "data" / "sample_cohort.csv"

    col_up, col_btn = st.columns([3, 1])
    with col_up:
        uploaded = st.file_uploader("Загрузить CSV-файл", type=["csv"], key="uploaded_csv")
    with col_btn:
        st.write("")
        load_sample = st.button("📂 data/sample_cohort.csv", key="load_sample", width="stretch")

    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.session_state["cohort_df"] = df
        st.session_state["cohort_source_name"] = uploaded.name
    elif load_sample:
        if sample_path.exists():
            df = pd.read_csv(sample_path)
            st.session_state["cohort_df"] = df
            st.session_state["cohort_source_name"] = "sample_cohort.csv"
        else:
            st.warning("Файл data/sample_cohort.csv не найден. Запустите scripts/generate_demo_data.py.")
            df = st.session_state.get("cohort_df")
    else:
        df = st.session_state.get("cohort_df")

    if df is not None:
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            st.error(f"В файле отсутствуют обязательные колонки: {', '.join(missing)}")
        else:
            try:
                screened = enrich_cohort(df)
            except Exception as exc:
                st.error(f"Ошибка обработки данных когорты: {exc}")
                screened = None

            if screened is not None and len(screened) > 0:
                n = len(screened)
                met_s = int((screened["disturbed_links"] >= 3).sum())

                st.markdown("")
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Пациентов", n)
                s2.metric("Метаболический синдром (≥3 звеньев)", f"{met_s} ({met_s / n * 100:.1f}%)")
                s3.metric("Средний TyG-индекс", f"{screened['tyg_index'].mean():.2f}")
                s4.metric("Среднее ТГ/ЛПВП", f"{screened['tg_hdl_ratio'].mean():.2f}")

                st.markdown("")
                st.subheader("Распределение уровней риска")
                counts = screened["risk_level"].value_counts().reindex(RISK_ORDER, fill_value=0)
                pie = px.pie(
                    values=counts.values,
                    names=counts.index,
                    color=counts.index,
                    color_discrete_map=RISK_COLORS,
                    hole=0.38,
                )
                pie.update_traces(textposition="inside", textinfo="percent+label")
                st.plotly_chart(pie, width="stretch")

                st.markdown("")
                st.subheader("Результаты скрининга (первые 20 строк)")
                preferred_cols = [
                    "patient_id", "sex", "age", "bmi",
                    "risk_level", "disturbed_links", "tyg_index", "tg_hdl_ratio",
                ]
                display_cols = [c for c in preferred_cols if c in screened.columns]
                st.dataframe(screened[display_cols].head(20), width="stretch", hide_index=True)

                csv_export = screened.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "📥 Скачать полные результаты скрининга (CSV)",
                    data=csv_export,
                    file_name="metabolic_screening_results.csv",
                    mime="text/csv",
                    key="download_screened_csv",
                )


# --- Вкладка 4: научная аналитика когорты ---
with tab4:
    st.subheader("Научная аналитика когорты")

    cohort_path = BASE_DIR / "data" / "sample_cohort.csv"
    has_uploaded_cohort = (
        "cohort_df" in st.session_state
        and st.session_state["cohort_df"] is not None
        and all(c in st.session_state["cohort_df"].columns for c in REQUIRED_COLS)
    )

    source_options = ["Встроенная демо-выборка (data/sample_cohort.csv)"]
    if has_uploaded_cohort:
        src_name = st.session_state.get("cohort_source_name", "загруженный CSV")
        source_options.append(f"Загруженная выборка ({src_name})")

    chosen_source = st.radio("Источник данных для анализа:", source_options, horizontal=True)

    raw_cohort = None
    if chosen_source.startswith("Загруженная") and has_uploaded_cohort:
        raw_cohort = st.session_state["cohort_df"]
    elif cohort_path.exists():
        raw_cohort = pd.read_csv(cohort_path)
    else:
        st.warning("Файл data/sample_cohort.csv не найден. Запустите scripts/generate_demo_data.py.")

    if raw_cohort is not None:
        cohort = enrich_cohort(raw_cohort)

        st.markdown("### Описательная статистика по группам риска")
        stats_df = describe_by_risk(cohort)
        display = stats_df.copy()
        display["Медиана (Q25–Q75)"] = display.apply(
            lambda r: f"{r['median']:.2f} ({r['q25']:.2f}–{r['q75']:.2f})", axis=1
        )
        display["Среднее ± SD"] = display.apply(
            lambda r: f"{r['mean']:.2f} ± {r['sd']:.2f}", axis=1
        )
        display = display[["metric", "risk_level", "n", "Медиана (Q25–Q75)", "Среднее ± SD"]]
        display = display.rename(columns={"metric": "Показатель", "risk_level": "Группа риска", "n": "N"})
        st.dataframe(display, width="stretch", hide_index=True)

        st.markdown("### Межгрупповые различия (критерий Краскела–Уоллиса)")
        kw_df = kruskal_wallis_table(cohort)
        if not kw_df.empty:
            kw_disp = kw_df[["metric", "h_stat", "p_formatted", "groups_n"]].rename(
                columns={
                    "metric": "Показатель",
                    "h_stat": "Критерий H",
                    "p_formatted": "p-значение",
                    "groups_n": "Групп",
                }
            )
            st.dataframe(kw_disp, width="stretch", hide_index=True)

        st.markdown("### Матрица корреляций (Спирмен)")
        corr = spearman_correlation(cohort)
        corr_disp = corr.rename(index=CORR_LABELS, columns=CORR_LABELS)
        heatmap = px.imshow(
            corr_disp,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1.0,
            zmax=1.0,
            aspect="auto",
        )
        st.plotly_chart(heatmap, width="stretch")

        st.markdown("### Сравнительный ROC-анализ предикторов")
        target_label = st.radio(
            "Целевой исход для ROC-кривых:",
            [
                "Высокий риск МС (≥ 3 нарушенных звеньев)",
                "Независимый таргет (≥ 2 среди ИМТ, АД, ЛПВП — без глюкозы и ТГ)",
            ],
            horizontal=True,
            key="roc_target_mode",
        )
        target_mode = "ms" if target_label.startswith("Высокий") else "non_glycemic_lipid"

        roc = roc_analysis(cohort, score_col="tyg_index", target_mode=target_mode)
        comp = compare_roc_predictors(cohort, target_mode=target_mode)

        roc_fig = go.Figure()
        palette = ["#006D77", "#e76f51", "#2a9d8f", "#e9c46a", "#264653"]
        for idx, item in enumerate(comp):
            roc_fig.add_trace(
                go.Scatter(
                    x=item["fpr"],
                    y=item["tpr"],
                    mode="lines",
                    name=f"{item['label']} (AUC = {item['auc']:.3f})",
                    line=dict(width=3 if item["predictor"] == "tyg_index" else 2, color=palette[idx % len(palette)]),
                )
            )
        roc_fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Случайный (AUC = 0.500)",
                line=dict(dash="dash", color="gray"),
            )
        )
        roc_fig.update_layout(
            xaxis_title="FPR (1 — специфичность)",
            yaxis_title="Чувствительность (TPR)",
            height=440,
            legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98),
        )
        st.plotly_chart(roc_fig, width="stretch")

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("AUC (TyG)", f"{roc['auc']:.3f}", f"95% ДИ: {roc['auc_ci_low']:.3f}–{roc['auc_ci_high']:.3f}")
        r2.metric("Чувствительность", f"{roc['sensitivity'] * 100:.1f}%", f"порог ≥ {roc['threshold']:.2f}")
        r3.metric("Специфичность", f"{roc['specificity'] * 100:.1f}%", f"Юден J = {roc['youden_j']:.3f}")
        r4.metric("Баланс выборки", f"{roc['n_pos']} / {roc['n_neg']}", "позитив / негатив")

        comp_tbl = pd.DataFrame([
            {
                "Предиктор": c["label"],
                "AUC": round(c["auc"], 3),
                "95% ДИ": f"{c['auc_ci_low']:.3f}–{c['auc_ci_high']:.3f}",
                "Порог (Юден)": round(c["threshold"], 2),
                "Se, %": round(c["sensitivity"] * 100, 1),
                "Sp, %": round(c["specificity"] * 100, 1),
                "Индекс Юдена J": round(c["youden_j"], 3),
            }
            for c in comp
        ])
        st.dataframe(comp_tbl, width="stretch", hide_index=True)

        st.markdown("### Сравнительные Boxplot по группам риска")
        available_metrics = {k: v for k, v in METRIC_LABELS.items() if k in cohort.columns}
        metric_choice = st.selectbox(
            "Показатель для boxplot",
            options=list(available_metrics.values()),
            key="box_metric",
        )
        metric_key = [k for k, v in available_metrics.items() if v == metric_choice][0]
        box = px.box(
            cohort,
            x="risk_level",
            y=metric_key,
            color="risk_level",
            category_orders={"risk_level": RISK_ORDER},
            color_discrete_map=RISK_COLORS,
            labels={"risk_level": "Группа риска", metric_key: metric_choice},
        )
        st.plotly_chart(box, width="stretch")


# --- Вкладка 5: методология ---
with tab5:
    st.subheader("Методология")
    st.caption(f"Проект разработан в {UNIVERSITY_NAME}, {FACULTY_NAME}, {DEPARTMENT_NAME}.")

    st.markdown(
        """
        Модель оценивает **пять метаболических звеньев** (критерии IDF / JIS / ВНОК).
        При указании окружности талии (> 0 см) используется классический критерий
        абдоминального ожирения; при её отсутствии модель автоматически переходит на
        оценку по ИМТ. Пороговые значения задаются в `config/thresholds.json`.

        | Звено | Критерий нарушения |
        | --- | --- |
        | Глюкоза натощак | ≥ 5.6 ммоль/л |
        | Триглицериды | ≥ 1.7 ммоль/л |
        | Холестерин ЛПВП | < 1.0 ммоль/л (М) / < 1.3 ммоль/л (Ж) |
        | Абдоминальное ожирение / ИМТ | ОТ ≥ 94 см (М) / ≥ 80 см (Ж) или ИМТ ≥ 25 кг/м² |
        | Артериальное давление | ≥ 130/85 мм рт. ст. |

        ### Формулы расчёта
        - **ИМТ** = масса (кг) / рост (м)²
        - **TyG-индекс** = ln( ТГ[мг/дл] × Глюкоза[мг/дл] / 2 )
          - 1 ммоль/л глюкозы = 18.016 мг/дл
          - 1 ммоль/л триглицеридов = 88.57 мг/дл
        - **Отношение ТГ/ЛПВП** = ТГ[ммоль/л] / ЛПВП[ммоль/л]
        - **Среднее АД (MAP)** = (САД + 2 × ДАД) / 3

        ### Стратификация интегрального риска

        | Нарушено звеньев | Уровень риска |
        | --- | --- |
        | 0 | Низкий |
        | 1–2 | Умеренный |
        | 3–4 | Высокий |
        | 5 | Очень высокий |
        """
    )

    st.markdown(DISCLAIMER)
