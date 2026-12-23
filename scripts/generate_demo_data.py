"""Генерация демонстрационной выборки на 150 обезличенных пациентов.

Имитирует структуру выборок NHANES/UCI: демография (пол, возраст),
антропометрия (рост, масса -> ИМТ) и метаболические показатели
(глюкоза натощак, триглицериды, ЛПВП, артериальное давление).

Первые 6 строк — контрольные клинические случаи ядра (Норма М/Ж, Пре-МС,
Латентная дислипидемия, Выраженный МС, Тяжёлый МС), значения которых
в точности совпадают с модульными тестами. Остальные 144 строки
генерируются структурной моделью с физиологически достоверными
корреляциями между компонентами метаболического синдрома: ИМТ и латентный
фактор риска (инсулинорезистентность) повышают глюкозу, триглицериды и АД
и снижают ЛПВП; АД и липидные нарушения нарастают с возрастом.

Использование:
    python scripts/generate_demo_data.py

Результат:
    data/sample_cohort.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_TOTAL = 150
N_CONTROL = 6

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_PATH = DATA_DIR / "sample_cohort.csv"

COLUMNS = [
    "patient_id",
    "sex",
    "age",
    "height_cm",
    "weight_kg",
    "glucose_mmol",
    "triglycerides_mmol",
    "hdl_mmol",
    "systolic_mmhg",
    "diastolic_mmhg",
]

# 6 контрольных клинических случаев:
# (sex, age, height_cm, weight_kg, glucose_mmol, tg_mmol, hdl_mmol, sbp, dbp)
CONTROL_CASES = [
    ("M", 35, 178.0, 78.0, 5.0, 1.5, 1.2, 120, 78),     # 1. Норма (М)
    ("F", 32, 165.0, 62.0, 5.2, 1.4, 1.5, 118, 75),     # 2. Норма (Ж)
    ("M", 48, 180.0, 90.0, 5.8, 1.6, 1.1, 128, 82),     # 3. Пре-МС
    ("F", 45, 168.0, 60.0, 5.1, 2.0, 1.1, 120, 76),     # 4. Латентная дислипидемия
    ("M", 55, 175.0, 105.0, 6.2, 2.2, 0.95, 125, 80),   # 5. Выраженный МС
    ("F", 58, 160.0, 120.0, 7.8, 3.0, 0.8, 165, 100),   # 6. Тяжёлый МС
]


def _clip(value: float, low: float, high: float) -> float:
    return float(np.clip(value, low, high))


def generate_synthetic(n: int, rng: np.random.Generator) -> list[list]:
    """Сгенерировать n синтетических пациентов со связными показателями."""
    rows = []
    for _ in range(n):
        sex = "M" if rng.random() < 0.5 else "F"
        age = int(np.clip(rng.normal(48.0, 14.0), 20, 80))

        # Рост (см), пол-зависимый.
        height_mean = 175.0 if sex == "M" else 162.0
        height = _clip(rng.normal(height_mean, 7.0), 148.0, 200.0)

        # Латентный фактор метаболического риска (инсулинорезистентность).
        z = rng.normal(0.0, 1.0)

        # ИМТ -> масса тела.
        sex_bmi_adj = 0.6 if sex == "F" else 0.0
        bmi_mean = 23.5 + 2.8 * z + 0.03 * (age - 50) + sex_bmi_adj
        bmi = _clip(rng.normal(bmi_mean, 3.2), 16.5, 55.0)
        weight = bmi * (height / 100.0) ** 2

        # Глюкоза натощак (ммоль/л).
        glu_mean = 4.9 + 0.09 * (bmi - 25) + 0.35 * z + 0.006 * (age - 50)
        glucose = _clip(rng.normal(glu_mean, 0.5), 3.6, 13.0)

        # Триглицериды (ммоль/л), логнормальное распределение (правое плечо).
        tg_log_mean = np.log(1.3) + 0.10 * (bmi - 25) + 0.45 * z + 0.008 * (age - 50)
        tg = _clip(np.exp(rng.normal(tg_log_mean, 0.35)), 0.35, 8.0)

        # Холестерин ЛПВП (ммоль/л), у женщин в среднем выше.
        hdl_base = 1.5 if sex == "F" else 1.25
        hdl = _clip(
            rng.normal(
                hdl_base - 0.018 * (bmi - 25) - 0.15 * z - 0.003 * (age - 50), 0.22
            ),
            0.5,
            2.8,
        )

        # Артериальное давление (мм рт. ст.).
        sbp = _clip(rng.normal(112 + 0.55 * (age - 30) + 3.0 * (bmi - 25) + 6.0 * z, 11), 90, 210)
        dbp = _clip(rng.normal(74 + 0.25 * (age - 30) + 1.4 * (bmi - 25) + 2.8 * z, 8), 58, 125)

        rows.append([
            sex,
            age,
            round(height, 1),
            round(weight, 1),
            round(glucose, 2),
            round(tg, 2),
            round(hdl, 2),
            round(sbp),
            round(dbp),
        ])
    return rows


def build_dataframe() -> pd.DataFrame:
    """Собрать полный датафрейм: контрольные случаи + синтетика."""
    rng = np.random.default_rng(SEED)

    records = []
    for i, case in enumerate(CONTROL_CASES):
        sex, age, height, weight, glu, tg, hdl, sbp, dbp = case
        records.append({
            "patient_id": f"P{i + 1:03d}",
            "sex": sex,
            "age": age,
            "height_cm": height,
            "weight_kg": weight,
            "glucose_mmol": glu,
            "triglycerides_mmol": tg,
            "hdl_mmol": hdl,
            "systolic_mmhg": sbp,
            "diastolic_mmhg": dbp,
        })

    synthetic = generate_synthetic(N_TOTAL - N_CONTROL, rng)
    for j, row in enumerate(synthetic):
        records.append({
            "patient_id": f"P{N_CONTROL + j + 1:03d}",
            "sex": row[0],
            "age": row[1],
            "height_cm": row[2],
            "weight_kg": row[3],
            "glucose_mmol": row[4],
            "triglycerides_mmol": row[5],
            "hdl_mmol": row[6],
            "systolic_mmhg": row[7],
            "diastolic_mmhg": row[8],
        })

    return pd.DataFrame(records, columns=COLUMNS)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = build_dataframe()
    df = df.astype({"sex": str, "age": int, "systolic_mmhg": int, "diastolic_mmhg": int})

    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print(f"Сгенерировано строк: {len(df)}")
    print(f"Файл: {OUTPUT_PATH}")
    print("\nПервые 6 строк (контрольные случаи):")
    print(df.head(N_CONTROL).to_string(index=False))
    print("\nСтатистика (min / mean / max):")
    print(
        df[
            ["age", "height_cm", "weight_kg", "glucose_mmol",
             "triglycerides_mmol", "hdl_mmol", "systolic_mmhg", "diastolic_mmhg"]
        ]
        .agg(["min", "mean", "max"])
        .round(2)
    )


if __name__ == "__main__":
    main()
