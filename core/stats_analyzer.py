"""Статистическая валидация модели на демонстрационной когорте.

Модуль рассчитывает описательную статистику по группам риска, матрицу
корреляций Спирмена и диагностическую эффективность TyG-индекса (ROC/AUC)
без внешних зависимостей (только numpy + pandas).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core.risk_engine import evaluate, load_thresholds

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "sample_cohort.csv"

RISK_ORDER = ["Низкий", "Умеренный", "Высокий", "Очень высокий"]

METRICS = [
    "glucose_mmol",
    "triglycerides_mmol",
    "hdl_mmol",
    "bmi",
    "systolic_mmhg",
    "diastolic_mmhg",
    "tyg_index",
]

METRIC_LABELS = {
    "glucose_mmol": "Глюкоза, ммоль/л",
    "triglycerides_mmol": "Триглицериды, ммоль/л",
    "hdl_mmol": "ЛПВП, ммоль/л",
    "bmi": "ИМТ, кг/м²",
    "systolic_mmhg": "САД, мм рт. ст.",
    "diastolic_mmhg": "ДАД, мм рт. ст.",
    "tyg_index": "TyG-индекс",
}

# Показатели корреляционной матрицы: биохимия + итоговый балл риска.
CORR_COLUMNS = METRICS + ["disturbed_links"]
CORR_LABELS = {**METRIC_LABELS, "disturbed_links": "Балл риска (звеньев)"}


def enrich_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Дополнить когорту расчётными колонками: bmi, tyg_index, risk_level, disturbed_links."""
    thr = load_thresholds()
    rows = []
    for _, r in df.iterrows():
        res = evaluate(
            dict(
                sex=r["sex"], weight_kg=r["weight_kg"], height_cm=r["height_cm"],
                glucose_mmol=r["glucose_mmol"], triglycerides_mmol=r["triglycerides_mmol"],
                hdl_mmol=r["hdl_mmol"], systolic_mmhg=r["systolic_mmhg"],
                diastolic_mmhg=r["diastolic_mmhg"],
            ),
            thresholds=thr,
        )
        rows.append((res["bmi"], res["tyg_index"], res["risk_level"], res["disturbed_links"]))
    out = df.copy()
    out["bmi"] = [r[0] for r in rows]
    out["tyg_index"] = [r[1] for r in rows]
    out["risk_level"] = [r[2] for r in rows]
    out["disturbed_links"] = [r[3] for r in rows]
    return out


def load_cohort(path: str | Path | None = None) -> pd.DataFrame:
    """Загрузить когорту из CSV и дополнить расчётными показателями."""
    p = Path(path) if path is not None else DATA_PATH
    return enrich_cohort(pd.read_csv(p))


def describe_by_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Описательная статистика показателей по группам риска (медиана, IQR, M±SD)."""
    records = []
    for level in RISK_ORDER:
        sub = df[df["risk_level"] == level]
        for metric in METRICS:
            vals = sub[metric].dropna()
            if vals.empty:
                continue
            records.append({
                "risk_level": level,
                "metric": METRIC_LABELS[metric],
                "n": int(len(vals)),
                "median": round(float(vals.median()), 2),
                "q25": round(float(vals.quantile(0.25)), 2),
                "q75": round(float(vals.quantile(0.75)), 2),
                "mean": round(float(vals.mean()), 2),
                "sd": round(float(vals.std(ddof=1)), 2),
            })
    return pd.DataFrame(records)


def spearman_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """Матрица корреляций Спирмена между показателями и баллом риска."""
    return df[CORR_COLUMNS].corr(method="spearman")


def _auc_mann_whitney(score, y) -> float:
    """AUC через статистику Манна-Уитни (с учётом совпадений)."""
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(score).rank(method="average").to_numpy()
    rank_sum_pos = float(ranks[y == 1].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def roc_analysis(df: pd.DataFrame) -> dict:
    """ROC-анализ TyG-индекса для выявления высокого риска (>= 3 звеньев).

    Возвращает AUC, точки ROC-кривой и оптимальный порог (по индексу Юдена)
    с чувствительностью и специфичностью.
    """
    score = df["tyg_index"].to_numpy()
    y = (df["disturbed_links"] >= 3).astype(int).to_numpy()

    auc = _auc_mann_whitney(score, y)

    # Точки ROC-кривой (сортировка по убыванию балла).
    idx = np.argsort(-score, kind="mergesort")
    y_sorted = y[idx]
    n_pos = float((y == 1).sum())
    n_neg = float((y == 0).sum())
    tp = np.cumsum(y_sorted == 1).astype(float)
    fp = np.cumsum(y_sorted == 0).astype(float)
    fpr = np.concatenate([[0.0], fp / n_neg])
    tpr = np.concatenate([[0.0], tp / n_pos])

    # Оптимальный порог по индексу Юдена (J = Se + Sp - 1).
    thresholds = np.unique(score)[::-1]
    best_thr, best_se, best_sp = float(thresholds[0]), 0.0, 0.0
    best_j = -1.0
    for t in thresholds:
        pred = score >= t
        tp_n = int(((pred == 1) & (y == 1)).sum())
        fp_n = int(((pred == 1) & (y == 0)).sum())
        fn_n = int(((pred == 0) & (y == 1)).sum())
        tn_n = int(((pred == 0) & (y == 0)).sum())
        se = tp_n / n_pos
        sp = tn_n / n_neg
        j = se + sp - 1.0
        if j > best_j:
            best_j, best_thr, best_se, best_sp = j, float(t), se, sp

    return {
        "auc": float(auc),
        "fpr": [float(x) for x in fpr],
        "tpr": [float(x) for x in tpr],
        "threshold": best_thr,
        "sensitivity": float(best_se),
        "specificity": float(best_sp),
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
    }


__all__ = [
    "RISK_ORDER",
    "METRIC_LABELS",
    "CORR_LABELS",
    "enrich_cohort",
    "load_cohort",
    "describe_by_risk",
    "spearman_correlation",
    "roc_analysis",
]
