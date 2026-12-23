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


def screen_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Прогнать ядро расчёта по всем строкам выборки."""
    out = df.copy()
    rows = []
    for _, r in df.iterrows():
        res = evaluate(
            dict(
                sex=r["sex"], weight_kg=r["weight_kg"], height_cm=r["height_cm"],
                glucose_mmol=r["glucose_mmol"], triglycerides_mmol=r["triglycerides_mmol"],
                hdl_mmol=r["hdl_mmol"], systolic_mmhg=r["systolic_mmhg"],
                diastolic_mmhg=r["diastolic_mmhg"],
            ),
            thresholds=THRESHOLDS,
        )
        rows.append((res["risk_level"], res["disturbed_links"], res["tyg_index"]))
    out["risk_level"] = [r[0] for r in rows]
    out["disturbed_links"] = [r[1] for r in rows]
    out["tyg_index"] = [r[2] for r in rows]
    return out


def system_card(title: str, body_html: str, abnormal: bool) -> str:
    """Карточка системы обмена веществ."""
    color = "#c62828" if abnormal else "#2e7d32"
    icon = "⚠️" if abnormal else "✅"
    return f"""
    <div style="border:2px solid {color}; border-radius:12px; padding:14px; min-height:118px; background:#fafafa;">
        <div style="font-weight:700; color:{color}; font-size:15px;">{icon} {title}</div>
        <div style="font-size:13px; margin-top:8px; line-height:1.55;">{body_html}</div>
    </div>
    """


st.set_page_config(
    page_title="Риск метаболического синдрома",
    page_icon="🫀",
    layout="wide",
)

# Инициализация состояния параметров.
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)

# --- Боковая панель ---
with st.sidebar:
    st.title("⚙️ Параметры пациента")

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
st.title("🫀 Прогностическая модель оценки риска метаболического синдрома")
st.caption("Экспресс-скрининг за 1 минуту · ядро расчёта v0.1.0")

patient = build_patient()
result = evaluate(patient, thresholds=THRESHOLDS)

tab1, tab2, tab3 = st.tabs([
    "⏱️ Экспресс-оценка за 1 минуту",
    "📊 Пакетный скрининг выборки",
    "📚 Методология модели",
])

# --- Вкладка 1: экспресс-оценка ---
with tab1:
    risk = result["risk_level"]
    links = result["disturbed_links"]
    color = RISK_COLORS[risk]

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

    scores = radar_scores(patient, result)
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

    with st.expander("Текстовое заключение"):
        for line in result["conclusions"]:
            st.markdown(f"- {line}")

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
            screened = screen_dataframe(df)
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
