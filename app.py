"""Веб-сервис «Прогностическая модель оценки риска метаболического синдрома».

MVP на Streamlit: экспресс-оценка за 1 минуту, пакетный скрининг выборки
и методологическая справка. Вся логика расчёта вынесена в core.risk_engine.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Гарантируем импорт пакета core при запуске из любого каталога.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.risk_engine import PatientData, evaluate, load_thresholds  # noqa: E402
from core.stats_analyzer import (  # noqa: E402
    CORR_LABELS,
    METRIC_LABELS,
    describe_by_risk,
    enrich_cohort,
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
    ("Демо-профиль №1 · Норма (М)", dict(sex="M", age=35, height_cm=178.0, weight_kg=78.0, glucose_mmol=5.0, triglycerides_mmol=1.5, hdl_mmol=1.2, systolic_mmhg=120, diastolic_mmhg=78)),
    ("Демо-профиль №2 · Норма (Ж)", dict(sex="F", age=32, height_cm=165.0, weight_kg=62.0, glucose_mmol=5.2, triglycerides_mmol=1.4, hdl_mmol=1.5, systolic_mmhg=118, diastolic_mmhg=75)),
    ("Демо-профиль №3 · Пре-МС", dict(sex="M", age=48, height_cm=180.0, weight_kg=90.0, glucose_mmol=5.8, triglycerides_mmol=1.6, hdl_mmol=1.1, systolic_mmhg=128, diastolic_mmhg=82)),
    ("Демо-профиль №4 · Латентная дислипидемия", dict(sex="F", age=45, height_cm=168.0, weight_kg=60.0, glucose_mmol=5.1, triglycerides_mmol=2.0, hdl_mmol=1.1, systolic_mmhg=120, diastolic_mmhg=76)),
    ("Демо-профиль №5 · Выраженный МС", dict(sex="M", age=55, height_cm=175.0, weight_kg=105.0, glucose_mmol=6.2, triglycerides_mmol=2.2, hdl_mmol=0.95, systolic_mmhg=125, diastolic_mmhg=80)),
    ("Демо-профиль №6 · Тяжёлый МС", dict(sex="F", age=58, height_cm=160.0, weight_kg=120.0, glucose_mmol=7.8, triglycerides_mmol=3.0, hdl_mmol=0.8, systolic_mmhg=165, diastolic_mmhg=100)),
]

DEFAULTS = dict(
    sex="M", age=45,
    height_cm=172.0, weight_kg=80.0,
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

# Названия для шапки (замените на актуальные).
UNIVERSITY_NAME = "Астраханский государственный университет им. В. Н. Татищева"
FACULTY_NAME = "Агро-биологический факультет"
DEPARTMENT_NAME = "кафедра фундаментальной биологии и биомедицины"
SERVICE_TITLE = "Прогностическая модель оценки риска метаболического синдрома"
SERVICE_SUBTITLE = "Экспресс-скрининг за 1 минуту"


def build_patient() -> PatientData:
    """Собрать PatientData из состояния боковой панели."""
    return PatientData(
        sex=st.session_state["sex"],
        weight_kg=float(st.session_state["weight_kg"]),
        height_cm=float(st.session_state["height_cm"]),
        glucose_mmol=float(st.session_state["glucose_mmol"]),
        triglycerides_mmol=float(st.session_state["triglycerides_mmol"]),
        hdl_mmol=float(st.session_state["hdl_mmol"]),
        systolic_mmhg=float(st.session_state["systolic_mmhg"]),
        diastolic_mmhg=float(st.session_state["diastolic_mmhg"]),
    )


def radar_scores(patient: PatientData, result: dict) -> dict:
    """Нормализованные (0–1) отклонения от нормы по 5 осям."""
    thr = THRESHOLDS
    hdl_thr = thr["hdl_mmol_male"] if patient.sex.upper() == "M" else thr["hdl_mmol_female"]

    glu = np.clip((patient.glucose_mmol - thr["glucose_fasting_mmol"]) / (7.0 - thr["glucose_fasting_mmol"]), 0, 1)
    tg = np.clip((patient.triglycerides_mmol - thr["triglycerides_mmol"]) / (3.4 - thr["triglycerides_mmol"]), 0, 1)
    hdl = np.clip((hdl_thr - patient.hdl_mmol) / hdl_thr, 0, 1)
    bmi = np.clip((result["bmi"] - thr["bmi_overweight"]) / (35.0 - thr["bmi_overweight"]), 0, 1)
    sbp = np.clip((patient.systolic_mmhg - thr["systolic_mmhg"]) / 40.0, 0, 1)
    dbp = np.clip((patient.diastolic_mmhg - thr["diastolic_mmhg"]) / 25.0, 0, 1)

    return {
        "Глюкоза": float(glu),
        "Триглицериды": float(tg),
        "ЛПВП": float(hdl),
        "ИМТ": float(bmi),
        "АД": float(max(sbp, dbp)),
    }


def build_report(patient: PatientData, result: dict, age: int, as_markdown: bool = True) -> str:
    """Сформировать текстовый отчёт по индивидуальной оценке (.md или .txt)."""
    sex_txt = "Мужской" if patient.sex.upper() == "M" else "Женский"

    def header(text: str) -> str:
        return f"## {text}" if as_markdown else text.upper()

    lines = [
        "# Отчёт: оценка риска метаболического синдрома" if as_markdown
        else "ОТЧЁТ: ОЦЕНКА РИСКА МЕТАБОЛИЧЕСКОГО СИНДРОМА",
        "",
        header("Параметры пациента"),
        f"- Пол: {sex_txt}",
        f"- Возраст: {age} лет",
        f"- Рост: {patient.height_cm:g} см",
        f"- Вес: {patient.weight_kg:g} кг",
        f"- Глюкоза натощак: {patient.glucose_mmol:g} ммоль/л",
        f"- Триглицериды: {patient.triglycerides_mmol:g} ммоль/л",
        f"- ЛПВП: {patient.hdl_mmol:g} ммоль/л",
        f"- АД: {patient.systolic_mmhg:g}/{patient.diastolic_mmhg:g} мм рт. ст.",
        "",
        header("Результаты"),
        f"- ИМТ: {result['bmi']:.1f} кг/м² ({result['bmi_category']})",
        f"- TyG-индекс: {result['tyg_index']:.2f}",
        f"- Нарушено звеньев: {result['disturbed_links']} из 5",
        f"- Интегральный риск: {result['risk_level']}",
        "",
        header("Заключение"),
    ]
    lines += [f"- {line}" for line in result["conclusions"]]
    lines += ["", DISCLAIMER if as_markdown else DISCLAIMER.replace("**", "")]
    return "\n".join(lines)


def system_card(title: str, body_html: str, abnormal: bool) -> str:
    """Карточка системы обмена веществ (стилизация через assets/style.css)."""
    cls = "ms-card--abnormal" if abnormal else "ms-card--normal"
    icon = "⚠️" if abnormal else "✅"
    return (
        f"<div class='ms-card {cls}'>"
        f"<div class='ms-card--title'>{icon} {title}</div>"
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
    """Академическая шапка: логотипы слева/справа, название по центру."""
    col1, col2, col3 = st.columns([1, 3, 1], vertical_alignment="center")
    with col1:
        render_logo(UNI_LOGO, "Логотип<br>университета", 110)
    with col2:
        st.markdown(
            f"<h1 style='text-align:center; font-size:1.55rem; color:#006D77; margin:0; line-height:1.25;'>{SERVICE_TITLE}</h1>"
            f"<p style='text-align:center; color:#5B6B73; margin:6px 0 0; font-size:0.95rem;'>{UNIVERSITY_NAME}</p>"
            f"<p style='text-align:center; color:#5B6B73; margin:2px 0 0; font-size:0.85rem;'>{FACULTY_NAME} · {DEPARTMENT_NAME}</p>",
            unsafe_allow_html=True,
        )
    with col3:
        render_logo(FAC_LOGO, "Логотип<br>факультета", 110)
    st.markdown("")


def render_sidebar_header() -> None:
    """Компактная шапка вверху боковой панели."""
    col1, col2 = st.columns([1, 2], vertical_alignment="center")
    with col1:
        render_logo(UNI_LOGO, "Логотип<br>университета", 64)
    with col2:
        st.markdown(
            f"<div style='font-weight:700; color:#006D77; font-size:0.92rem; line-height:1.25;'>{SERVICE_TITLE}</div>"
            f"<div style='font-size:0.72rem; color:#5B6B73; margin-top:2px;'>{FACULTY_NAME}</div>"
            f"<div style='font-size:0.68rem; color:#5B6B73; margin-top:1px;'>{DEPARTMENT_NAME}</div>",
            unsafe_allow_html=True,
        )


def risk_index_100(scores: dict) -> float:
    """Интегральный индекс метаболического риска 0–100 (среднее отклонений)."""
    return round(sum(scores.values()) / len(scores) * 100, 1)


st.set_page_config(
    page_title="Риск метаболического синдрома",
    page_icon="🫀",
    layout="wide",
)

load_css()

# Инициализация состояния параметров.
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)

# --- Боковая панель ---
with st.sidebar:
    render_sidebar_header()
    st.divider()
    st.markdown("**Параметры пациента**")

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
    st.number_input("Глюкоза натощак, ммоль/л", min_value=2.0, max_value=25.0, step=0.1, key="glucose_mmol")
    st.number_input("Триглицериды, ммоль/л", min_value=0.2, max_value=12.0, step=0.1, key="triglycerides_mmol")
    st.number_input("ЛПВП, ммоль/л", min_value=0.2, max_value=3.5, step=0.05, key="hdl_mmol")
    st.number_input("САД, мм рт. ст.", min_value=70, max_value=250, step=1, key="systolic_mmhg")
    st.number_input("ДАД, мм рт. ст.", min_value=40, max_value=150, step=1, key="diastolic_mmhg")

    st.divider()
    st.caption(DISCLAIMER)

# --- Основная область ---
render_header()
st.caption(f"{SERVICE_SUBTITLE} · ядро расчёта v0.1.0 · интерфейс v1.3.0")

patient = build_patient()
result = evaluate(patient, thresholds=THRESHOLDS)

tab1, tab2, tab3, tab4 = st.tabs([
    "⏱️ Экспресс-оценка за 1 минуту",
    "📊 Пакетный скрининг выборки",
    "📚 Методология модели",
    "🔬 Научная аналитика когорты",
])

# --- Вкладка 1: экспресс-оценка ---
with tab1:
    risk = result["risk_level"]
    links = result["disturbed_links"]
    color = RISK_COLORS[risk]
    scores = radar_scores(patient, result)
    index = risk_index_100(scores)

    st.markdown(
        f"""
        <div style="background-color:{color}; padding:22px; border-radius:16px; text-align:center; color:white;">
            <div style="font-size:14px; letter-spacing:1.5px;">ИНТЕГРАЛЬНЫЙ РИСК</div>
            <div style="font-size:46px; font-weight:800; line-height:1.2;">{risk}</div>
            <div style="font-size:14px; margin-top:6px; opacity:0.95;">Нарушено метаболических звеньев: {links} из 5</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")

    m1, m2, m3 = st.columns(3)
    m1.metric("Индекс массы тела", f"{result['bmi']:.1f} кг/м²", result["bmi_category"])
    m2.metric("TyG-индекс", f"{result['tyg_index']:.2f}")
    m3.metric("Нарушено звеньев", f"{links} / 5")

    st.markdown("")
    st.subheader("Интегральный индекс метаболического риска")
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=index,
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
                "threshold": {"line": {"color": "#1F2937", "width": 3}, "thickness": 0.75, "value": index},
            },
        )
    )
    gauge.update_layout(height=260, margin=dict(l=30, r=30, t=30, b=10))
    st.plotly_chart(gauge, width="stretch")
    st.caption("Индекс 0–100 — среднее нормализованное отклонение по 5 метаболическим осям.")

    st.markdown("")
    st.subheader("Разбор 4 систем обмена веществ")

    c = result["criteria"]
    cols = st.columns(4)
    with cols[0]:
        st.markdown(
            system_card(
                "Углеводный обмен",
                f"Глюкоза: <b>{c['glucose']['value']:g}</b> ммоль/л<br>Порог: {c['glucose']['threshold']}",
                c["glucose"]["abnormal"],
            ),
            unsafe_allow_html=True,
        )
    with cols[1]:
        lipid_abn = c["triglycerides"]["abnormal"] or c["hdl"]["abnormal"]
        st.markdown(
            system_card(
                "Липидный обмен",
                f"ТГ: <b>{c['triglycerides']['value']:g}</b> ммоль/л<br>ЛПВП: <b>{c['hdl']['value']:g}</b> ммоль/л",
                lipid_abn,
            ),
            unsafe_allow_html=True,
        )
    with cols[2]:
        st.markdown(
            system_card(
                "Масса тела",
                f"ИМТ: <b>{result['bmi']:.1f}</b> кг/м²<br>{result['bmi_category']}",
                c["bmi"]["abnormal"],
            ),
            unsafe_allow_html=True,
        )
    with cols[3]:
        st.markdown(
            system_card(
                "Артериальное давление",
                f"АД: <b>{c['blood_pressure']['value']}</b> мм рт. ст.<br>Порог: {c['blood_pressure']['threshold']}",
                c["blood_pressure"]["abnormal"],
            ),
            unsafe_allow_html=True,
        )

    st.markdown("")
    st.subheader("Лепестковая диаграмма отклонений от нормы")

    labels = list(scores.keys())
    values = list(scores.values())
    radar = go.Figure(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=labels + [labels[0]],
            fill="toself",
            line=dict(color=color, width=2),
            name="Отклонение от нормы",
        )
    )
    radar.update_layout(
        polar=dict(radialaxis=dict(range=[0, 1], tickvals=[0, 0.5, 1])),
        showlegend=False,
        height=380,
        margin=dict(l=70, r=70, t=40, b=40),
    )
    st.plotly_chart(radar, width="stretch")

    st.markdown("")
    st.subheader("Симулятор «Что если?»: прогноз модификации образа жизни")
    weight_loss = st.slider("Снижение массы тела", 0, 20, 0, step=1, format="%d%%", key="weight_loss")
    if weight_loss > 0:
        new_weight = patient.weight_kg * (1 - weight_loss / 100.0)
        new_patient = PatientData(
            sex=patient.sex,
            weight_kg=new_weight,
            height_cm=patient.height_cm,
            glucose_mmol=patient.glucose_mmol,
            triglycerides_mmol=patient.triglycerides_mmol,
            hdl_mmol=patient.hdl_mmol,
            systolic_mmhg=patient.systolic_mmhg,
            diastolic_mmhg=patient.diastolic_mmhg,
        )
        new_result = evaluate(new_patient, thresholds=THRESHOLDS)
        new_links = new_result["disturbed_links"]
        new_risk = new_result["risk_level"]

        w1, w2, w3 = st.columns(3)
        w1.metric("Масса тела (после)", f"{new_weight:.1f} кг",
                  delta=f"{new_weight - patient.weight_kg:+.1f} кг", delta_color="inverse")
        w2.metric("ИМТ (после)", f"{new_result['bmi']:.1f} кг/м²",
                  delta=f"{new_result['bmi'] - result['bmi']:+.1f}", delta_color="inverse")
        w3.metric("Нарушено звеньев", f"{new_links} / 5",
                  delta=new_links - links, delta_color="inverse")

        if new_risk != risk:
            st.success(f"Категория риска: **{risk}** → **{new_risk}**")
        else:
            st.info(f"Категория риска не изменилась (**{risk}**): снижения массы на {weight_loss}% "
                    f"недостаточно для перехода на более низкий уровень.")
    else:
        st.caption("Подвиньте ползунок, чтобы увидеть, как снижение массы тела повлияет на ИМТ и категорию риска.")
    st.caption("Симуляция учитывает только изменение ИМТ; глюкоза, липиды и АД считаются неизменными.")

    with st.expander("Текстовое заключение"):
        for line in result["conclusions"]:
            st.markdown(f"- {line}")

    st.markdown("")
    st.subheader("Скачать заключение")
    fmt = st.radio("Формат", ["Markdown (.md)", "Текст (.txt)"], horizontal=True, key="report_format")
    as_md = fmt.startswith("Markdown")
    report = build_report(patient, result, int(st.session_state["age"]), as_markdown=as_md)
    fname = "отчет_метаболический_синдром.md" if as_md else "отчет_метаболический_синдром.txt"
    mime = "text/markdown" if as_md else "text/plain"
    st.download_button(
        "📥 Скачать заключение",
        data=report.encode("utf-8"),
        file_name=fname,
        mime=mime,
        key="download_report",
    )

# --- Вкладка 2: пакетный скрининг ---
with tab2:
    st.subheader("Пакетный скрининг выборки")
    st.markdown(
        "Загрузите CSV с колонками `sex, age, height_cm, weight_kg, glucose_mmol, "
        "triglycerides_mmol, hdl_mmol, systolic_mmhg, diastolic_mmhg`."
    )

    sample_path = Path(__file__).resolve().parent / "data" / "sample_cohort.csv"

    col_up, col_btn = st.columns([3, 1])
    with col_up:
        uploaded = st.file_uploader("Загрузить CSV-файл", type=["csv"], key="uploaded_csv")
    with col_btn:
        st.write("")
        load_sample = st.button("📂 data/sample_cohort.csv", key="load_sample", width="stretch")

    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.session_state["cohort_df"] = df
    elif load_sample:
        if sample_path.exists():
            df = pd.read_csv(sample_path)
            st.session_state["cohort_df"] = df
        else:
            st.warning("Файл data/sample_cohort.csv не найден. Запустите scripts/generate_demo_data.py.")
            df = st.session_state.get("cohort_df")
    else:
        df = st.session_state.get("cohort_df")

    if df is not None:
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            st.error(f"В файле отсутствуют колонки: {', '.join(missing)}")
        else:
            screened = enrich_cohort(df)
            n = len(screened)
            met_s = int((screened["disturbed_links"] >= 3).sum())

            st.markdown("")
            s1, s2, s3 = st.columns(3)
            s1.metric("Пациентов", n)
            s2.metric("Метаболический синдром (≥3 звеньев)", f"{met_s} ({met_s / n * 100:.1f}%)")
            s3.metric("Средний TyG-индекс", f"{screened['tyg_index'].mean():.2f}")

            st.markdown("")
            st.subheader("Распределение уровней риска")
            counts = screened["risk_level"].value_counts().reindex(RISK_ORDER, fill_value=0)
            pie = px.pie(
                values=counts.values,
                names=counts.index,
                color=counts.index,
                color_discrete_map=RISK_COLORS,
                hole=0.35,
            )
            pie.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(pie, width="stretch")

            st.markdown("")
            st.subheader("Первые строки результатов скрининга")
            st.dataframe(
                screened[["patient_id", "sex", "age", "risk_level", "disturbed_links", "tyg_index"]].head(20),
                width="stretch",
            )

# --- Вкладка 3: методология ---
with tab3:
    st.subheader("Методология модели")
    st.caption(f"Проект разработан в {UNIVERSITY_NAME}, {FACULTY_NAME}, {DEPARTMENT_NAME}.")

    st.markdown(
        """
        Модель оценивает **пять метаболических звеньев** (IDF 2005 / ВНОК 2009),
        адаптированных под доступность ИМТ вместо окружности талии. Пороговые
        значения задаются в `config/thresholds.json`.

        | Звено | Критерий нарушения |
        | --- | --- |
        | Глюкоза натощак | ≥ 5.6 ммоль/л |
        | Триглицериды | ≥ 1.7 ммоль/л |
        | Холестерин ЛПВП | < 1.0 ммоль/л (М) / < 1.3 ммоль/л (Ж) |
        | ИМТ | ≥ 25 (избыточная масса) / ≥ 30 (ожирение) |
        | Артериальное давление | ≥ 130/85 мм рт. ст. |

        ### Формулы расчёта
        - **ИМТ** = масса (кг) / рост (м)²
        - **TyG-индекс** = ln( ТГ[мг/дл] × Глюкоза[мг/дл] / 2 )
          - 1 ммоль/л глюкозы = 18.016 мг/дл
          - 1 ммоль/л триглицеридов = 88.57 мг/дл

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

# --- Вкладка 4: научная аналитика когорты ---
with tab4:
    st.subheader("Научная аналитика когорты")

    cohort_path = Path(__file__).resolve().parent / "data" / "sample_cohort.csv"
    if not cohort_path.exists():
        st.warning("Файл data/sample_cohort.csv не найден. Запустите scripts/generate_demo_data.py.")
    else:
        cohort = enrich_cohort(pd.read_csv(cohort_path))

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

        st.markdown("### ROC-кривая TyG-индекса (выявление высокого риска МС)")
        roc = roc_analysis(cohort)
        roc_fig = go.Figure()
        roc_fig.add_trace(go.Scatter(
            x=roc["fpr"], y=roc["tpr"], mode="lines",
            name=f"AUC = {roc['auc']:.3f}",
            line=dict(width=3, color="#1f77b4"),
        ))
        roc_fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Случайный (AUC = 0.5)",
            line=dict(dash="dash", color="gray"),
        ))
        roc_fig.update_layout(
            xaxis_title="FPR (1 — специфичность)",
            yaxis_title="Чувствительность (TPR)",
            height=420,
        )
        st.plotly_chart(roc_fig, width="stretch")

        r1, r2, r3 = st.columns(3)
        r1.metric("AUC", f"{roc['auc']:.3f}")
        r2.metric("Чувствительность", f"{roc['sensitivity']:.2f}", help="на оптимальном пороге")
        r3.metric("Специфичность", f"{roc['specificity']:.2f}", help="на оптимальном пороге")
        st.caption(
            f"Оптимальный порог TyG (индекс Юдена): {roc['threshold']:.2f} · "
            f"высокий риск: {roc['n_pos']} пациентов, остальные: {roc['n_neg']}"
        )

        st.markdown("### Сравнительные Boxplot по группам риска")
        metric_choice = st.selectbox(
            "Показатель для boxplot",
            options=list(METRIC_LABELS.values()),
            key="box_metric",
        )
        metric_key = [k for k, v in METRIC_LABELS.items() if v == metric_choice][0]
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
