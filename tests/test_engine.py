"""Модульные тесты ядра расчёта риска метаболического синдрома.

6 контрольных примеров:
    1. Норма (М)
    2. Норма (Ж)
    3. Пре-МС
    4. Латентная дислипидемия
    5. Выраженный МС
    6. Тяжёлый МС
"""

import math

import pytest

from core.risk_engine import (
    GLUCOSE_MG_PER_MMOL,
    TRIGLYCERIDES_MG_PER_MMOL,
    PatientData,
    assess_criteria,
    assess_metabolic_links,
    calculate_bmi,
    calculate_tyg,
    count_metabolic_links,
    evaluate,
    load_thresholds,
    stratify_risk,
)

THRESHOLDS = load_thresholds()


def _case(sex, w, h, glu, tg, hdl, sbp, dbp):
    return PatientData(
        sex=sex,
        weight_kg=w,
        height_cm=h,
        glucose_mmol=glu,
        triglycerides_mmol=tg,
        hdl_mmol=hdl,
        systolic_mmhg=sbp,
        diastolic_mmhg=dbp,
    )


# --- ИМТ ---


def test_bmi_calculation():
    assert calculate_bmi(78, 178) == pytest.approx(78 / 1.78 ** 2)
    assert calculate_bmi(120, 160) == pytest.approx(46.875)


def test_bmi_rejects_invalid_input():
    with pytest.raises(ValueError):
        calculate_bmi(70, 0)
    with pytest.raises(ValueError):
        calculate_bmi(0, 170)


# --- TyG-индекс ---


def test_tyg_formula():
    # Сверка с эталонной формулой в мг/дл.
    assert calculate_tyg(1.5, 5.0) == pytest.approx(
        math.log((1.5 * TRIGLYCERIDES_MG_PER_MMOL) * (5.0 * GLUCOSE_MG_PER_MMOL) / 2.0)
    )


def test_tyg_sanity_value():
    # Известное значение: ТГ 1.5 ммоль/л, глюкоза 5.0 ммоль/л -> TyG ~ 8.697.
    assert calculate_tyg(1.5, 5.0) == pytest.approx(8.697, abs=1e-3)


# --- Стратификация риска ---


def test_stratify_risk_levels():
    assert stratify_risk(0) == "Низкий"
    assert stratify_risk(1) == "Умеренный"
    assert stratify_risk(2) == "Умеренный"
    assert stratify_risk(3) == "Высокий"
    assert stratify_risk(4) == "Высокий"
    assert stratify_risk(5) == "Очень высокий"


# --- 6 контрольных примеров ---


@pytest.mark.parametrize(
    "case, expected_links, expected_risk, expected_bmi_category",
    [
        # 1. Норма (М)
        (_case("M", 78, 178, 5.0, 1.5, 1.2, 120, 78), 0, "Низкий", "Норма"),
        # 2. Норма (Ж)
        (_case("F", 62, 165, 5.2, 1.4, 1.5, 118, 75), 0, "Низкий", "Норма"),
        # 3. Пре-МС (избыточный ИМТ + пограничная гликемия)
        (_case("M", 90, 180, 5.8, 1.6, 1.1, 128, 82), 2, "Умеренный", "Избыточная масса тела"),
        # 4. Латентная дислипидемия (изолированно ТГ и ЛПВП)
        (_case("F", 60, 168, 5.1, 2.0, 1.1, 120, 76), 2, "Умеренный", "Норма"),
        # 5. Выраженный МС (4 звена)
        (_case("M", 105, 175, 6.2, 2.2, 0.95, 125, 80), 4, "Высокий", "Ожирение"),
        # 6. Тяжёлый МС (все 5 звеньев)
        (_case("F", 120, 160, 7.8, 3.0, 0.8, 165, 100), 5, "Очень высокий", "Ожирение"),
    ],
)
def test_control_cases(case, expected_links, expected_risk, expected_bmi_category):
    result = evaluate(case, thresholds=THRESHOLDS)

    assert result["disturbed_links"] == expected_links
    assert result["risk_level"] == expected_risk
    assert result["bmi_category"] == expected_bmi_category

    # Число звеньев согласовано с флагами критериев.
    assert count_metabolic_links(result["criteria"]) == expected_links
    assert stratify_risk(expected_links) == expected_risk


def test_evaluate_returns_conclusions_for_every_block():
    case = _case("M", 105, 175, 6.2, 2.2, 0.95, 125, 80)
    result = evaluate(case, thresholds=THRESHOLDS)

    text = "\n".join(result["conclusions"])
    assert "ИМТ" in text
    assert "Глюкоза" in text
    assert "Липидный профиль" in text
    assert "АД" in text
    assert "TyG-индекс" in text
    assert "Интегральный риск" in text


def test_evaluate_accepts_dict_input():
    data = dict(
        sex="M",
        weight_kg=78,
        height_cm=178,
        glucose_mmol=5.0,
        triglycerides_mmol=1.5,
        hdl_mmol=1.2,
        systolic_mmhg=120,
        diastolic_mmhg=78,
    )
    result = evaluate(data, thresholds=THRESHOLDS)
    assert result["risk_level"] == "Низкий"
    assert result["disturbed_links"] == 0


def test_sex_is_validated():
    bad = _case("X", 78, 178, 5.0, 1.5, 1.2, 120, 78)
    with pytest.raises(ValueError):
        assess_criteria(bad, THRESHOLDS)


def test_assess_metabolic_links():
    # Тяжёлый МС: все 4 звена — «нарушение» (severity 2).
    severe = _case("F", 120, 160, 7.8, 3.0, 0.8, 165, 100)
    r = evaluate(severe, thresholds=THRESHOLDS)
    links = assess_metabolic_links(severe, r, THRESHOLDS)
    assert [l["name"] for l in links] == ["Углеводный", "Липидный", "Эндокринный", "Сосудистый"]
    assert [l["severity"] for l in links] == [2, 2, 2, 2]

    # Норма (М): все звенья в норме (severity 0).
    normal = _case("M", 78, 178, 5.0, 1.5, 1.2, 120, 78)
    r2 = evaluate(normal, thresholds=THRESHOLDS)
    links2 = assess_metabolic_links(normal, r2, THRESHOLDS)
    assert [l["severity"] for l in links2] == [0, 0, 0, 0]


def test_waist_circumference_overrides_bmi_criterion():
    # Нормальный ИМТ (~23.1), но окружность талии выше порога для мужчин (>= 94 см).
    p = PatientData(
        sex="M",
        weight_kg=75.0,
        height_cm=180.0,
        glucose_mmol=5.0,
        triglycerides_mmol=1.2,
        hdl_mmol=1.3,
        systolic_mmhg=120,
        diastolic_mmhg=78,
        waist_cm=98.0,
    )
    res = evaluate(p, thresholds=THRESHOLDS)
    assert res["obesity_method"] == "waist"
    assert res["waist_cm"] == pytest.approx(98.0)
    assert res["criteria"]["bmi"]["abnormal"] is True
    assert res["disturbed_links"] == 1
    assert res["risk_level"] == "Умеренный"
    links = assess_metabolic_links(p, res, THRESHOLDS)
    assert links[2]["severity"] == 1


def test_additional_indices_and_validation():
    p = _case("M", 78, 178, 5.0, 1.5, 1.2, 120, 78)
    res = evaluate(p, thresholds=THRESHOLDS)
    assert res["tg_hdl_ratio"] == pytest.approx(1.5 / 1.2)
    assert res["map_mmhg"] == pytest.approx((120 + 2 * 78) / 3.0, abs=0.1)
    assert res["pulse_pressure_mmhg"] == pytest.approx(42.0)
    assert 0.0 <= res["continuous_risk_index"] <= 100.0

    with pytest.raises(ValueError):
        calculate_tyg(0.0, 5.0)
    with pytest.raises(ValueError):
        calculate_tyg(1.5, -1.0)

