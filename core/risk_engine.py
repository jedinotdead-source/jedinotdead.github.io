"""Ядро прогностической модели оценки риска метаболического синдрома.

Чистая математическая и биохимическая логика расчёта. Модуль не зависит от
веб-фреймворков и библиотек обработки данных — только стандартная библиотека.

Модель оценивает 5 метаболических звеньев (IDF / JIS / ВНОК):

    1. Глюкоза натощак   >= 5.6 ммоль/л
    2. Триглицериды      >= 1.7 ммоль/л
    3. Холестерин ЛПВП   < 1.0 ммоль/л (М) / < 1.3 ммоль/л (Ж)
    4. Абдоминальное ожирение / ИМТ:
       - при указании окружности талии (> 0): >= 94 см (М) / >= 80 см (Ж)
       - при отсутствии окружности талии (fallback): ИМТ >= 25 кг/м2
    5. АД                >= 130/85 мм рт. ст.

Дополнительно рассчитываются:
    * ИМТ = масса (кг) / рост (м)^2
    * TyG-индекс = ln( ТГ[мг/дл] * Глюкоза[мг/дл] / 2 )
    * Отношение ТГ/ЛПВП (суррогатный маркер атерогенности и ИР)
    * Среднее артериальное давление (MAP) и пульсовое давление (PP)
    * Непрерывный индекс метаболической тяжести (0–100)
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
    waist_cm: float | None = None  # окружность талии, см (опционально)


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
    if triglycerides_mmol <= 0:
        raise ValueError("Уровень триглицеридов должен быть больше нуля")
    if glucose_mmol <= 0:
        raise ValueError("Уровень глюкозы должен быть больше нуля")
    tg_mgdl = triglycerides_mmol * TRIGLYCERIDES_MG_PER_MMOL
    glu_mgdl = glucose_mmol * GLUCOSE_MG_PER_MMOL
    return math.log((tg_mgdl * glu_mgdl) / 2.0)


def calculate_tg_hdl_ratio(triglycerides_mmol: float, hdl_mmol: float) -> float:
    """Коэффициент ТГ / ХС-ЛПВП (индекс атерогенности и ИР)."""
    if triglycerides_mmol < 0:
        raise ValueError("Уровень триглицеридов не может быть отрицательным")
    if hdl_mmol <= 0:
        raise ValueError("Уровень ХС-ЛПВП должен быть больше нуля")
    return triglycerides_mmol / hdl_mmol


def calculate_map(systolic_mmhg: float, diastolic_mmhg: float) -> float:
    """Среднее артериальное давление (MAP), мм рт. ст."""
    return (systolic_mmhg + 2.0 * diastolic_mmhg) / 3.0


def calculate_pulse_pressure(systolic_mmhg: float, diastolic_mmhg: float) -> float:
    """Пульсовое давление (PP = САД - ДАД), мм рт. ст."""
    return systolic_mmhg - diastolic_mmhg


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


def _waist_threshold(sex: str, thresholds: dict) -> float:
    if sex == "M":
        return float(thresholds.get("waist_cm_male", 94.0))
    return float(thresholds.get("waist_cm_female", 80.0))


def _has_waist(patient: PatientData) -> bool:
    return patient.waist_cm is not None and float(patient.waist_cm) > 0


def assess_criteria(patient: PatientData, thresholds: dict) -> dict:
    """Оценить каждый из 5 критериев; вернуть словарь результатов."""
    sex = _normalize_sex(patient.sex)
    bmi = calculate_bmi(patient.weight_kg, patient.height_cm)
    hdl_threshold = (
        thresholds["hdl_mmol_male"] if sex == "M" else thresholds["hdl_mmol_female"]
    )

    if _has_waist(patient):
        waist_val = float(patient.waist_cm)
        waist_thr = _waist_threshold(sex, thresholds)
        obesity_block = {
            "name": "Окружность талии",
            "value": round(waist_val, 1),
            "unit": "см",
            "threshold": f">= {waist_thr:g} см ({'М' if sex == 'M' else 'Ж'})",
            "abnormal": waist_val >= waist_thr,
        }
    else:
        obesity_block = {
            "name": "Индекс массы тела",
            "value": round(bmi, 2),
            "unit": "кг/м2",
            "threshold": (
                f">= {thresholds['bmi_overweight']} (избыточная масса) / "
                f">= {thresholds['bmi_obesity']} (ожирение)"
            ),
            "abnormal": bmi >= thresholds["bmi_overweight"],
        }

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
        "bmi": obesity_block,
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


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def calculate_axis_scores(
    patient: PatientData,
    thresholds: dict,
    bmi: float | None = None,
) -> dict[str, float]:
    """Нормализованные (0–1) отклонения от порогов по 5 метаболическим осям."""
    sex = _normalize_sex(patient.sex)
    if bmi is None:
        bmi = calculate_bmi(patient.weight_kg, patient.height_cm)
    hdl_thr = thresholds["hdl_mmol_male"] if sex == "M" else thresholds["hdl_mmol_female"]

    glu = _clip01((patient.glucose_mmol - thresholds["glucose_fasting_mmol"]) / (7.0 - thresholds["glucose_fasting_mmol"]))
    tg = _clip01((patient.triglycerides_mmol - thresholds["triglycerides_mmol"]) / (3.4 - thresholds["triglycerides_mmol"]))
    hdl = _clip01((hdl_thr - patient.hdl_mmol) / hdl_thr)

    if _has_waist(patient):
        waist_thr = _waist_threshold(sex, thresholds)
        # Полная шкала отклонения: +20 см сверх порога IDF/ВНОК -> 1.0
        anthro = _clip01((float(patient.waist_cm) - waist_thr) / 20.0)
        anthro_label = "Талия"
    else:
        anthro = _clip01((bmi - thresholds["bmi_overweight"]) / (35.0 - thresholds["bmi_overweight"]))
        anthro_label = "ИМТ"

    sbp = _clip01((patient.systolic_mmhg - thresholds["systolic_mmhg"]) / 40.0)
    dbp = _clip01((patient.diastolic_mmhg - thresholds["diastolic_mmhg"]) / 25.0)

    return {
        "Глюкоза": round(glu, 4),
        "Триглицериды": round(tg, 4),
        "ЛПВП": round(hdl, 4),
        anthro_label: round(anthro, 4),
        "АД": round(max(sbp, dbp), 4),
    }


def calculate_continuous_risk_index(axis_scores: dict[str, float]) -> float:
    """Интегральный индекс метаболической тяжести (0–100)."""
    return round(sum(axis_scores.values()) / len(axis_scores) * 100.0, 1)


def build_conclusions(
    patient: PatientData,
    criteria: dict,
    bmi: float,
    tyg: float,
    disturbed_links: int,
    risk_level: str,
    thresholds: dict,
    tg_hdl_ratio: float | None = None,
) -> list[str]:
    """Сформировать текстовые заключения по блокам и интегральное."""
    lines = []

    if _has_waist(patient):
        sex = _normalize_sex(patient.sex)
        waist_thr = _waist_threshold(sex, thresholds)
        status = "выше порога абдоминального ожирения" if float(patient.waist_cm) >= waist_thr else "в норме"
        lines.append(
            f"Окружность талии {float(patient.waist_cm):g} см — {status} (порог >= {waist_thr:g} см); "
            f"ИМТ {bmi:.1f} кг/м2 ({bmi_category(bmi, thresholds).lower()})."
        )
    else:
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

    if tg_hdl_ratio is not None:
        lines.append(f"TyG-индекс: {tyg:.2f}; отношение ТГ/ЛПВП: {tg_hdl_ratio:.2f}.")
    else:
        lines.append(f"TyG-индекс: {tyg:.2f}.")
    lines.append(f"Нарушено метаболических звеньев: {disturbed_links} из 5.")
    lines.append(f"Интегральный риск: {risk_level}.")

    return lines


def evaluate(patient, thresholds=None):
    """Полный расчёт: ИМТ, TyG, ТГ/ЛПВП, MAP, критерии, число звеньев, риск, заключения.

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
    tg_hdl = calculate_tg_hdl_ratio(patient.triglycerides_mmol, patient.hdl_mmol)
    map_mmhg = calculate_map(patient.systolic_mmhg, patient.diastolic_mmhg)
    pulse_pressure = calculate_pulse_pressure(patient.systolic_mmhg, patient.diastolic_mmhg)
    criteria = assess_criteria(patient, thresholds)
    disturbed_links = count_metabolic_links(criteria)
    risk_level = stratify_risk(disturbed_links)
    axis_scores = calculate_axis_scores(patient, thresholds, bmi=bmi)
    continuous_risk = calculate_continuous_risk_index(axis_scores)
    conclusions = build_conclusions(
        patient, criteria, bmi, tyg, disturbed_links, risk_level, thresholds, tg_hdl_ratio=tg_hdl
    )

    return {
        "bmi": round(bmi, 2),
        "bmi_category": bmi_category(bmi, thresholds),
        "waist_cm": round(float(patient.waist_cm), 1) if _has_waist(patient) else None,
        "obesity_method": "waist" if _has_waist(patient) else "bmi",
        "tyg_index": round(tyg, 3),
        "tg_hdl_ratio": round(tg_hdl, 3),
        "map_mmhg": round(map_mmhg, 1),
        "pulse_pressure_mmhg": round(pulse_pressure, 1),
        "axis_scores": axis_scores,
        "continuous_risk_index": continuous_risk,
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

    # 3. Эндокринный (окружность талии при наличии, иначе ИМТ)
    if _has_waist(patient):
        waist = float(patient.waist_cm)
        waist_thr = _waist_threshold(sex, thr)
        if waist < waist_thr:
            endo_sev = 0
        elif waist < waist_thr + 8.0:
            endo_sev = 1
        else:
            endo_sev = 2
        links.append({
            "name": "Эндокринный",
            "severity": endo_sev,
            "value": f"ОТ {waist:g} см · ИМТ {bmi:.1f} кг/м²",
            "reference": f"ОТ < {waist_thr:g} см ({'М' if sex == 'M' else 'Ж'})",
        })
    else:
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
    "GLUCOSE_MG_PER_MMOL",
    "TRIGLYCERIDES_MG_PER_MMOL",
    "calculate_bmi",
    "calculate_tyg",
    "calculate_tg_hdl_ratio",
    "calculate_map",
    "calculate_pulse_pressure",
    "calculate_axis_scores",
    "calculate_continuous_risk_index",
    "load_thresholds",
    "assess_criteria",
    "count_metabolic_links",
    "stratify_risk",
    "bmi_category",
    "build_conclusions",
    "evaluate",
    "assess_metabolic_links",
]
