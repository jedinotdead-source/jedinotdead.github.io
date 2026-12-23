"""Ядро прогностической модели оценки риска метаболического синдрома.

Чистая математическая и биохимическая логика расчёта. Модуль не зависит от
веб-фреймворков и библиотек обработки данных — только стандартная библиотека.

Модель оценивает 5 метаболических звеньев (IDF / ВНОК, адаптировано под
доступность ИМТ вместо окружности талии):

    1. Глюкоза натощак   >= 5.6 ммоль/л
    2. Триглицериды      >= 1.7 ммоль/л
    3. Холестерин ЛПВП   < 1.0 ммоль/л (М) / < 1.3 ммоль/л (Ж)
    4. ИМТ               >= 25 кг/м2 (избыточная масса) / >= 30 кг/м2 (ожирение)
    5. АД                >= 130/85 мм рт. ст.

Дополнительно рассчитываются:
    * ИМТ = масса (кг) / рост (м)^2
    * TyG-индекс = ln( ТГ[мг/дл] * Глюкоза[мг/дл] / 2 )
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

# Коэффициенты пересчёта из ммоль/л в мг/дл.
GLUCOSE_MG_PER_MMOL = 18.016       # глюкоза: 1 ммоль/л = 18.016 мг/дл
TRIGLYCERIDES_MG_PER_MMOL = 88.57  # триглицериды: 1 ммоль/л = 88.57 мг/дл

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "thresholds.json"


@dataclass
class PatientData:
    """Входные данные пациента (все значения в единицах СИ)."""

    sex: str                     # 'M' или 'F'
    weight_kg: float             # масса тела, кг
    height_cm: float             # рост, см
    glucose_mmol: float          # глюкоза натощак, ммоль/л
    triglycerides_mmol: float    # триглицериды, ммоль/л
    hdl_mmol: float              # холестерин ЛПВП, ммоль/л
    systolic_mmhg: float         # систолическое АД, мм рт. ст.
    diastolic_mmhg: float        # диастолическое АД, мм рт. ст.


def calculate_bmi(weight_kg: float, height_cm: float) -> float:
    """Индекс массы тела, кг/м2."""
    height_m = height_cm / 100.0
    if height_m <= 0:
        raise ValueError("Рост должен быть больше нуля")
    if weight_kg <= 0:
        raise ValueError("Масса тела должна быть больше нуля")
    return weight_kg / (height_m * height_m)


def calculate_tyg(triglycerides_mmol: float, glucose_mmol: float) -> float:
    """TyG-индекс = ln( ТГ[мг/дл] * Глюкоза[мг/дл] / 2 )."""
    tg_mgdl = triglycerides_mmol * TRIGLYCERIDES_MG_PER_MMOL
    glu_mgdl = glucose_mmol * GLUCOSE_MG_PER_MMOL
    return math.log((tg_mgdl * glu_mgdl) / 2.0)


def load_thresholds(path: str | Path | None = None) -> dict:
    """Загрузить пороговые значения критериев из config/thresholds.json."""
    config_path = Path(path) if path is not None else CONFIG_PATH
    with open(config_path, encoding="utf-8") as fh:
        return json.load(fh)


def _normalize_sex(sex: str) -> str:
    """Привести пол к 'M' / 'F' и проверить корректность."""
    sex = str(sex).strip().upper()
    if sex not in ("M", "F"):
        raise ValueError(f"Пол должен быть 'M' или 'F', получено: {sex!r}")
    return sex


def assess_criteria(patient: PatientData, thresholds: dict) -> dict:
    """Оценить каждый из 5 критериев; вернуть словарь результатов."""
    sex = _normalize_sex(patient.sex)
    bmi = calculate_bmi(patient.weight_kg, patient.height_cm)
    hdl_threshold = (
        thresholds["hdl_mmol_male"] if sex == "M" else thresholds["hdl_mmol_female"]
    )

    return {
        "glucose": {
            "name": "Глюкоза натощак",
            "value": patient.glucose_mmol,
            "unit": "ммоль/л",
            "threshold": f">= {thresholds['glucose_fasting_mmol']} ммоль/л",
            "abnormal": patient.glucose_mmol >= thresholds["glucose_fasting_mmol"],
        },
        "triglycerides": {
            "name": "Триглицериды",
            "value": patient.triglycerides_mmol,
            "unit": "ммоль/л",
            "threshold": f">= {thresholds['triglycerides_mmol']} ммоль/л",
            "abnormal": patient.triglycerides_mmol >= thresholds["triglycerides_mmol"],
        },
        "hdl": {
            "name": "Холестерин ЛПВП",
            "value": patient.hdl_mmol,
            "unit": "ммоль/л",
            "threshold": f"< {hdl_threshold} ммоль/л ({'М' if sex == 'M' else 'Ж'})",
            "abnormal": patient.hdl_mmol < hdl_threshold,
        },
        "bmi": {
            "name": "Индекс массы тела",
            "value": round(bmi, 2),
            "unit": "кг/м2",
            "threshold": (
                f">= {thresholds['bmi_overweight']} (избыточная масса) / "
                f">= {thresholds['bmi_obesity']} (ожирение)"
            ),
            "abnormal": bmi >= thresholds["bmi_overweight"],
        },
        "blood_pressure": {
            "name": "Артериальное давление",
            "value": f"{patient.systolic_mmhg:g}/{patient.diastolic_mmhg:g}",
            "unit": "мм рт. ст.",
            "threshold": f">= {thresholds['systolic_mmhg']}/{thresholds['diastolic_mmhg']}",
            "abnormal": (
                patient.systolic_mmhg >= thresholds["systolic_mmhg"]
                or patient.diastolic_mmhg >= thresholds["diastolic_mmhg"]
            ),
        },
    }


def count_metabolic_links(criteria: dict) -> int:
    """Число нарушенных метаболических звеньев (0–5)."""
    return sum(1 for item in criteria.values() if item["abnormal"])


def stratify_risk(disturbed_links: int) -> str:
    """Стратификация интегрального риска по числу нарушенных звеньев."""
    if disturbed_links <= 0:
        return "Низкий"
    if disturbed_links <= 2:
        return "Умеренный"
    if disturbed_links <= 4:
        return "Высокий"
    return "Очень высокий"


def bmi_category(bmi: float, thresholds: dict) -> str:
    """Категория массы тела по ИМТ."""
    if bmi < thresholds["bmi_overweight"]:
        return "Норма"
    if bmi < thresholds["bmi_obesity"]:
        return "Избыточная масса тела"
    return "Ожирение"


def build_conclusions(patient, criteria, bmi, tyg, disturbed_links, risk_level, thresholds):
    """Сформировать текстовые заключения по блокам и интегральное."""
    lines = []

    lines.append(f"ИМТ {bmi:.1f} кг/м2 — {bmi_category(bmi, thresholds).lower()}.")

    if criteria["glucose"]["abnormal"]:
        lines.append(
            f"Глюкоза натощак {patient.glucose_mmol:g} ммоль/л — повышена "
            f"(порог {criteria['glucose']['threshold']})."
        )
    else:
        lines.append(f"Глюкоза натощак {patient.glucose_mmol:g} ммоль/л — в норме.")

    lipid_notes = []
    if criteria["triglycerides"]["abnormal"]:
        lipid_notes.append(
            f"триглицериды {patient.triglycerides_mmol:g} ммоль/л повышены "
            f"(порог {criteria['triglycerides']['threshold']})"
        )
    if criteria["hdl"]["abnormal"]:
        lipid_notes.append(
            f"ЛПВП {patient.hdl_mmol:g} ммоль/л снижен "
            f"(порог {criteria['hdl']['threshold']})"
        )
    if lipid_notes:
        lines.append("Липидный профиль: " + "; ".join(lipid_notes) + ".")
    else:
        lines.append("Липидный профиль: в пределах нормы.")

    if criteria["blood_pressure"]["abnormal"]:
        lines.append(
            f"АД {criteria['blood_pressure']['value']} мм рт. ст. — повышено "
            f"(порог {criteria['blood_pressure']['threshold']})."
        )
    else:
        lines.append(f"АД {criteria['blood_pressure']['value']} мм рт. ст. — в норме.")

    lines.append(f"TyG-индекс: {tyg:.2f}.")
    lines.append(f"Нарушено метаболических звеньев: {disturbed_links} из 5.")
    lines.append(f"Интегральный риск: {risk_level}.")

    return lines


def evaluate(patient, thresholds=None):
    """Полный расчёт: ИМТ, TyG, критерии, число звеньев, риск, заключения.

    patient — объект PatientData или словарь с теми же ключами.
    """
    if isinstance(patient, dict):
        patient = PatientData(**patient)
    if not isinstance(patient, PatientData):
        raise TypeError("patient должен быть PatientData или словарём")
    if thresholds is None:
        thresholds = load_thresholds()

    bmi = calculate_bmi(patient.weight_kg, patient.height_cm)
    tyg = calculate_tyg(patient.triglycerides_mmol, patient.glucose_mmol)
    criteria = assess_criteria(patient, thresholds)
    disturbed_links = count_metabolic_links(criteria)
    risk_level = stratify_risk(disturbed_links)
    conclusions = build_conclusions(
        patient, criteria, bmi, tyg, disturbed_links, risk_level, thresholds
    )

    return {
        "bmi": round(bmi, 2),
        "bmi_category": bmi_category(bmi, thresholds),
        "tyg_index": round(tyg, 3),
        "criteria": criteria,
        "disturbed_links": disturbed_links,
        "risk_level": risk_level,
        "conclusions": conclusions,
    }


def assess_metabolic_links(patient, result, thresholds=None):
    """Оценить 4 метаболических звена по трём уровням (0 норма / 1 погранично / 2 нарушение).

    Возвращает список словарей: name, severity, value, reference.
    """
    if thresholds is None:
        thresholds = load_thresholds()
    thr = thresholds
    sex = _normalize_sex(patient.sex)
    hdl_thr = thr["hdl_mmol_male"] if sex == "M" else thr["hdl_mmol_female"]
    bmi = result["bmi"]

    # 1. Углеводный (глюкоза натощак)
    glu = patient.glucose_mmol
    if glu < thr["glucose_fasting_mmol"]:
        glu_sev = 0
    elif glu < 7.0:
        glu_sev = 1
    else:
        glu_sev = 2
    links = [{
        "name": "Углеводный",
        "severity": glu_sev,
        "value": f"{glu:g} ммоль/л",
        "reference": f"< {thr['glucose_fasting_mmol']:g} ммоль/л",
    }]

    # 2. Липидный (ТГ + ЛПВП)
    tg = patient.triglycerides_mmol
    tg_sev = 0 if tg < thr["triglycerides_mmol"] else (1 if tg < 2.3 else 2)
    hdl = patient.hdl_mmol
    hdl_sev = 0 if hdl >= hdl_thr else (1 if hdl >= 0.9 * hdl_thr else 2)
    links.append({
        "name": "Липидный",
        "severity": max(tg_sev, hdl_sev),
        "value": f"ТГ {tg:g}, ЛПВП {hdl:g} ммоль/л",
        "reference": f"ТГ < {thr['triglycerides_mmol']:g}, ЛПВП >= {hdl_thr:g} ммоль/л",
    })

    # 3. Эндокринный (ИМТ / ожирение)
    if bmi < thr["bmi_overweight"]:
        bmi_sev = 0
    elif bmi < thr["bmi_obesity"]:
        bmi_sev = 1
    else:
        bmi_sev = 2
    links.append({
        "name": "Эндокринный",
        "severity": bmi_sev,
        "value": f"ИМТ {bmi:.1f} кг/м² ({result['bmi_category']})",
        "reference": "норма < 25, избыточная 25–29.9, ожирение >= 30",
    })

    # 4. Сосудистый (АД)
    sbp, dbp = patient.systolic_mmhg, patient.diastolic_mmhg
    if sbp >= 140 or dbp >= 90:
        bp_sev = 2
    elif sbp >= thr["systolic_mmhg"] or dbp >= thr["diastolic_mmhg"]:
        bp_sev = 1
    else:
        bp_sev = 0
    links.append({
        "name": "Сосудистый",
        "severity": bp_sev,
        "value": f"{sbp:g}/{dbp:g} мм рт. ст.",
        "reference": f"< {thr['systolic_mmhg']:g}/{thr['diastolic_mmhg']:g} мм рт. ст.",
    })

    return links


__all__ = [
    "PatientData",
    "calculate_bmi",
    "calculate_tyg",
    "load_thresholds",
    "assess_criteria",
    "count_metabolic_links",
    "stratify_risk",
    "bmi_category",
    "build_conclusions",
    "evaluate",
    "assess_metabolic_links",
]
